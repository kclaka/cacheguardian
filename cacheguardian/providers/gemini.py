"""Gemini provider: CachedContent lifecycle, promotion, safety lock, storage tracking."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import inspect
import json
import logging
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Optional

from cacheguardian.config import CacheGuardConfig
from cacheguardian.core.metrics import MetricsCollector
from cacheguardian.core.optimizer import sort_tools
from cacheguardian.core.promoter import CachePromoter
from cacheguardian.persistence.cache_registry import CacheRegistry
from cacheguardian.providers.base import CacheProvider
from cacheguardian.types import CacheMetrics, GeminiCacheBinding, Provider, SessionState

logger = logging.getLogger("cacheguardian")

_CACHE_FIELDS = {
    "system_instruction": "system_instruction", "systemInstruction": "system_instruction",
    "tools": "tools", "tool_config": "tool_config", "toolConfig": "tool_config",
}


@dataclass(frozen=True)
class _CachePromotion:
    prefix: dict[str, Any]
    digest: str
    content_count: int
    ttl: int
    expires_at: float


class GeminiProvider(CacheProvider):
    """Optimizes Google Gemini API requests for prompt caching.

    Key optimizations:
    - Implicit→Explicit promotion when cost-benefit analysis is positive
    - TTL optimization based on request frequency
    - Safety lock: disk-persisted cache registry for zombie cache cleanup
    - Storage cost tracking separate from input savings
    - Cross-worker awareness via L2 (if Redis available)
    """

    def __init__(
        self,
        config: CacheGuardConfig,
        gemini_client: Any = None,
        registry: CacheRegistry | None = None,
    ) -> None:
        super().__init__(config)
        self._metrics = MetricsCollector(config)
        self._promoter = CachePromoter(config)
        self.gemini_client = gemini_client
        self._registry = registry or CacheRegistry()
        self._promotion_lock = Lock()
        self._registry_lock = Lock()

    def get_provider(self) -> Provider:
        return Provider.GEMINI

    def prepare_request(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        """Apply Gemini-specific cache optimizations.

        Normalizes kwargs so that system_instruction and tools are inside the
        config dict (required by google-genai SDK v1.x where generate_content
        only accepts model, contents, and config).
        """
        kwargs = copy.copy(kwargs)

        # Normalize: move top-level system_instruction/tools into config dict
        config = self._get_config_dict(kwargs)

        if "system_instruction" in kwargs:
            config.setdefault("system_instruction", kwargs.pop("system_instruction"))
        if "tools" in kwargs:
            config.setdefault("tools", kwargs.pop("tools"))

        # 1. Sort tools if present (Gemini uses function declarations)
        if self.config.auto_fix:
            tools = config.get("tools")
            if isinstance(tools, list) and tools and all(isinstance(tool, dict) for tool in tools):
                config["tools"] = sort_tools(tools)

        kwargs["config"] = config
        return kwargs

    def prepare_to_send(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        if not self._acquire_cache_lock(kwargs, session):
            return kwargs
        try:
            plan = self._plan_prefix_cache(kwargs, session, self._active_binding(session))
            if isinstance(plan, _CachePromotion):
                name = self._create_explicit_cache(kwargs["model"], plan)
                return self._finish_promotion(kwargs, session, plan, name)
            return plan
        finally:
            self._promotion_lock.release()

    async def prepare_to_send_async(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        if not self._acquire_cache_lock(kwargs, session):
            return kwargs
        try:
            plan = await asyncio.to_thread(
                self._plan_prefix_cache, kwargs, session, self._active_binding(session),
            )
            if not isinstance(plan, _CachePromotion):
                return plan
            name = await self._create_explicit_cache_async(kwargs["model"], plan)
            if not name:
                return kwargs
            # Once Gemini allocates the cache, persist and bind it before releasing the lock.
            finish = asyncio.create_task(asyncio.to_thread(self._finish_promotion, kwargs, session, plan, name))
            try:
                return await asyncio.shield(finish)
            except asyncio.CancelledError:
                await finish
                raise
        finally:
            self._promotion_lock.release()

    def _acquire_cache_lock(self, kwargs: dict[str, Any], session: SessionState) -> bool:
        config = kwargs["config"]
        if (not self.config.auto_fix or self.gemini_client is None or session.request_count < 3
                or config.get("cached_content") or config.get("cachedContent")):
            return False
        # A live Python tool needs the SDK's local dispatcher. Per-call HTTP
        # overrides may target a different backend from the cache client.
        if config.get("http_options") or config.get("httpOptions") or any(
            not isinstance(tool, dict) and not callable(getattr(tool, "model_dump", None))
            for tool in config.get("tools") or ()
        ):
            return False
        # Other requests can send their full prompt while a cache is provisioned.
        return self._promotion_lock.acquire(blocking=False)

    def _active_binding(self, session: SessionState) -> GeminiCacheBinding | None:
        binding = session.gemini_cache_binding
        if binding and (time.monotonic() >= binding.expires_at or binding.name not in self._registry):
            session.gemini_cache_binding = None
            session.gemini_cache_name = None
            return None
        return binding

    def _plan_prefix_cache(
        self, kwargs: dict[str, Any], session: SessionState, binding: GeminiCacheBinding | None,
    ) -> dict[str, Any] | _CachePromotion:
        """Return the wire request or a prefix ready to provision on either transport."""
        config = kwargs["config"]
        turns = _explicit_turns(kwargs.get("contents"))
        # Snapshot precisely the values we will send to caches.create. Keep
        # whitespace and all schema keys when checking an external cache ID.
        prefix = {}
        for key, field in _CACHE_FIELDS.items():
            if config.get(key) is not None:
                if field in prefix:
                    return kwargs  # Conflicting SDK spelling and alias.
                prefix[field] = _fingerprint_value(config[key])
        try:
            if binding is None:
                previous = _explicit_turns((session.last_request_kwargs or {}).get("contents"))
                count = 0
                for current, prior in zip(turns[:-1], previous):
                    if _cache_json(_fingerprint_value(current)) != _cache_json(_fingerprint_value(prior)):
                        break
                    count += 1
            else:
                count = binding.content_count
                if count and count >= len(turns):
                    return kwargs
            if count:
                prefix["contents"] = _fingerprint_value(turns[:count])
            if not prefix:
                return kwargs
            serialized = _cache_json([kwargs["model"], prefix])
        except (TypeError, ValueError):
            # Opaque SDK values cannot establish an exact prefix match.
            return kwargs
        digest = hashlib.sha256(serialized.encode()).hexdigest()
        if binding is None:
            tokens = len(serialized) // 4
            if tokens < self.config.gemini_explicit_threshold:
                return kwargs
            ttl = self._calculate_optimal_ttl(session.average_request_interval_seconds())
            decision = self._promoter.evaluate_gemini_explicit(session, tokens, ttl_hours=ttl / 3600)
            if not decision.should_promote:
                return kwargs
            return _CachePromotion(prefix, digest, count, ttl, time.monotonic() + ttl)
        if binding.prefix_digest != digest:
            return kwargs
        return _cached_request(kwargs, binding)

    def extract_metrics(self, response: Any, model: str) -> CacheMetrics:
        return self._metrics.extract_gemini(response, model)

    def extract_request_parts(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Extract parts from Gemini's request format.

        Handles both top-level kwargs and config-based format (SDK v1.x).
        """
        config = self._get_config_dict(kwargs)
        system = config.get("system_instruction", config.get("systemInstruction", kwargs.get("system_instruction")))
        caller_cache = config.get("cached_content") or config.get("cachedContent")
        if caller_cache:
            system = {"cached_content": caller_cache, "system_instruction": system}
        tools = config.get("tools", kwargs.get("tools"))
        contents = kwargs.get("contents")
        if contents is not None and not isinstance(contents, (list, tuple)):
            contents = [contents]
        return {
            "model": kwargs.get("model", ""),
            "system": _fingerprint_value(system),
            "tools": _fingerprint_value(tools),
            "messages": _fingerprint_value(contents),
        }

    def get_min_cache_tokens(self, model: str) -> int:
        if "2.5" in model:
            return 1024
        return 4096  # conservative default

    def cleanup_stale_caches(self, max_age_hours: float = 2.0) -> int:
        """Clean up stale caches from the registry.

        This is the safety lock: even if the process crashes, the registry
        persists to disk and can clean up on next startup.

        Returns the number of caches cleaned up.
        """
        delete = self._cache_method("delete", asynchronous=False)
        if delete is None:
            return 0

        cleaned = 0
        for name in self._stale_cache_names(max_age_hours):
            try:
                delete(name=name)
            except Exception as e:
                if getattr(e, "code", None) != 404:
                    logger.warning("Failed to clean up cache %s: %s", name, e)
                    continue
            self._remove_cache(name)
            cleaned += 1
        return cleaned

    async def cleanup_stale_caches_async(self, max_age_hours: float = 2.0) -> int:
        """Delete stale caches through the native async client."""
        delete = self._cache_method("delete", asynchronous=True)
        if delete is None:
            return 0
        cleaned = 0
        for name in await asyncio.to_thread(self._stale_cache_names, max_age_hours):
            try:
                await delete(name=name)
            except Exception as e:
                if getattr(e, "code", None) != 404:
                    logger.warning("Failed to clean up cache %s: %s", name, e)
                    continue
            await asyncio.to_thread(self._remove_cache, name)
            cleaned += 1
        return cleaned

    def _stale_cache_names(self, max_age_hours: float) -> list[str]:
        with self._registry_lock:
            return [e["cache_name"] for e in self._registry.get_stale_entries(max_age_hours)]

    def _remove_cache(self, name: str) -> None:
        with self._registry_lock:
            self._registry.remove(name)
        logger.info("Cleaned up stale Gemini cache: %s", name)

    def _cache_method(self, name: str, *, asynchronous: bool) -> Any:
        client = self.gemini_client
        if asynchronous:
            client = getattr(client, "aio", client)
        method = getattr(getattr(client, "caches", None), name, None)
        if callable(method) and inspect.iscoroutinefunction(method) == asynchronous:
            return method
        return None

    @staticmethod
    def _get_config_dict(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Extract config as a mutable dict, converting from object if needed."""
        config = kwargs.get("config", {})
        if config is None:
            return {}
        if isinstance(config, dict):
            return dict(config)
        # GenerateContentConfig is a Pydantic model. Keep the original Python
        # values because the SDK uses schema classes and callable tools at runtime.
        fields_set = getattr(config, "model_fields_set", None)
        if fields_set is not None:
            return {name: value for name, value in config if value is not None or name in fields_set}

        # Retain support for dataclass config objects.
        result = {}
        for field_name in getattr(type(config), "__dataclass_fields__", {}):
            val = getattr(config, field_name, None)
            if val is not None:
                result[field_name] = val
        return result

    def _create_explicit_cache(self, model: str, plan: _CachePromotion) -> str | None:
        create = self._cache_method("create", asynchronous=False)
        if create is None:
            return None
        try:
            cache = create(model=model, config=_create_config(plan.prefix, plan.ttl))
            return getattr(cache, "name", None)
        except Exception as e:
            logger.warning("Failed to create Gemini explicit cache: %s", e)
            return None

    async def _create_explicit_cache_async(self, model: str, plan: _CachePromotion) -> str | None:
        create = self._cache_method("create", asynchronous=True)
        if create is None:
            return None
        try:
            config = await asyncio.to_thread(_create_config, plan.prefix, plan.ttl)
            cache = await create(model=model, config=config)
            return getattr(cache, "name", None)
        except Exception as e:
            logger.warning("Failed to create Gemini explicit cache: %s", e)
            return None

    def _finish_promotion(
        self, kwargs: dict[str, Any], session: SessionState, plan: _CachePromotion, name: str | None,
    ) -> dict[str, Any]:
        if not isinstance(name, str) or not name:
            return kwargs
        with self._registry_lock:
            self._registry.add(name, session.model, session.session_id, plan.ttl)
        binding = GeminiCacheBinding(name, plan.digest, plan.content_count, plan.expires_at)
        session.gemini_cache_binding = binding
        session.gemini_cache_name = name
        logger.info("Created Gemini explicit cache: %s (TTL: %ds)", name, plan.ttl)
        return _cached_request(kwargs, binding)

    def _calculate_optimal_ttl(self, avg_interval_seconds: float | None) -> int:
        """Calculate optimal TTL to minimize storage while avoiding expiry."""
        if avg_interval_seconds is None:
            return 3600  # 1 hour default

        # TTL should be at least 3x the average interval to handle variance
        min_ttl = int(avg_interval_seconds * 3)
        # Cap at 24 hours
        max_ttl = 86400
        # Floor at 5 minutes
        return max(300, min(min_ttl, max_ttl))


def _create_config(prefix: dict[str, Any], ttl: int) -> Any:
    from google.genai import types
    return types.CreateCachedContentConfig(**prefix, ttl=f"{ttl}s")


def _cached_request(kwargs: dict[str, Any], binding: GeminiCacheBinding) -> dict[str, Any]:
    if time.monotonic() >= binding.expires_at:
        return kwargs
    config = {key: value for key, value in kwargs["config"].items() if key not in _CACHE_FIELDS}
    config["cached_content"] = binding.name
    contents = kwargs.get("contents")
    if binding.content_count:
        contents = contents[binding.content_count:]
    return {**kwargs, "config": config, "contents": contents}


def _explicit_turns(contents: Any) -> list[Any]:
    """Only split explicit Content turns. The SDK groups shorthand parts itself."""
    if isinstance(contents, list):
        for item in contents:
            role = item.get("role") if isinstance(item, dict) else getattr(item, "role", None)
            parts = item.get("parts") if isinstance(item, dict) else getattr(item, "parts", None)
            if role not in ("user", "model") or parts is None:
                return []
        return contents
    return []


def _cache_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _fingerprint_value(value: Any) -> Any:
    """Describe Gemini prompt fields for hashing while keeping SDK arguments intact."""
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _fingerprint_value(item) for key, item in value.items()}
    if isinstance(value, bytes):
        return base64.urlsafe_b64encode(value).decode("ascii")
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        return dump(mode="json", exclude_none=True)
    if inspect.isfunction(value) or inspect.ismethod(value):
        return {
            "name": value.__name__,
            "description": inspect.getdoc(value),
            "signature": str(inspect.signature(value)),
        }
    return value
