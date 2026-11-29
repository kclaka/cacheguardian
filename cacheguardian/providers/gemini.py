"""Gemini provider: CachedContent lifecycle, promotion, safety lock, storage tracking."""

from __future__ import annotations

import base64
import copy
import hashlib
import inspect
import json
import logging
import time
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
        self._gemini_client = gemini_client
        self._registry = registry or CacheRegistry()
        self._promotion_lock = Lock()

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
        config = kwargs["config"]
        if (not self.config.auto_fix or self._gemini_client is None or session.request_count < 3
                or config.get("cached_content") or config.get("cachedContent")):
            return kwargs
        # A live Python tool needs the SDK's local dispatcher. Per-call HTTP
        # overrides may target a different backend from the cache client.
        if config.get("http_options") or config.get("httpOptions") or any(
            not isinstance(tool, dict) and not callable(getattr(tool, "model_dump", None))
            for tool in config.get("tools") or ()
        ):
            return kwargs
        # Other requests can send their full prompt while a cache is provisioned.
        if not self._promotion_lock.acquire(blocking=False):
            return kwargs
        try:
            return self._use_prefix_cache(kwargs, session)
        finally:
            self._promotion_lock.release()

    def _use_prefix_cache(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        config = kwargs["config"]
        contents = kwargs.get("contents")
        turns = _explicit_turns(contents)
        binding = session.gemini_cache_binding
        now = time.monotonic()
        if binding is not None and now >= binding.expires_at:
            session.gemini_cache_binding = None
            session.gemini_cache_name = None
            binding = None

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
            name = self._create_explicit_cache(kwargs["model"], session, prefix, ttl)
            if not name:
                return kwargs
            binding = GeminiCacheBinding(name, digest, count, now + ttl)
            session.gemini_cache_binding = binding
            session.gemini_cache_name = name
        elif binding.prefix_digest != digest:
            return kwargs

        wire_config = {key: value for key, value in config.items() if key not in _CACHE_FIELDS}
        wire_config["cached_content"] = binding.name
        return {**kwargs, "config": wire_config, "contents": turns[count:] if count else contents}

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
        if not self._gemini_client:
            return 0

        stale = self._registry.get_stale_entries(max_age_hours)
        cleaned = 0

        for entry in stale:
            try:
                self._gemini_client.caches.delete(entry["cache_name"])
                self._registry.remove(entry["cache_name"])
                logger.info("Cleaned up stale Gemini cache: %s", entry["cache_name"])
                cleaned += 1
            except Exception as e:
                logger.warning("Failed to clean up cache %s: %s", entry["cache_name"], e)

        return cleaned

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

    def _create_explicit_cache(
        self, model: str, session: SessionState, prefix: dict[str, Any], ttl_seconds: int,
    ) -> str | None:
        """Create an explicit CachedContent on Gemini."""
        try:
            from google.genai import types

            create = self._gemini_client.caches.create
            if inspect.iscoroutinefunction(create):
                # This synchronous provisioning hook runs in a worker for async
                # clients. Leave their loop-owned cache transport to the SDK.
                return None
            cache = create(
                model=model, config=types.CreateCachedContentConfig(**prefix, ttl=f"{ttl_seconds}s"),
            )
            if not isinstance(cache.name, str) or not cache.name:
                return None

            # Register in safety lock
            self._registry.add(
                cache_name=cache.name,
                model=session.model,
                session_id=session.session_id,
                ttl_seconds=ttl_seconds,
            )

            logger.info("Created Gemini explicit cache: %s (TTL: %ds)", cache.name, ttl_seconds)
            return cache.name

        except Exception as e:
            logger.warning("Failed to create Gemini explicit cache: %s", e)
            return None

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
