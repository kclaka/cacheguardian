"""Abstract base class for provider-specific cache optimization."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Optional

from cacheguardian.config import CacheGuardConfig
from cacheguardian.types import CacheBreakWarning, CacheMetrics, Provider, SessionState


class CacheProvider(ABC):
    """Base class for provider-specific cache optimization."""

    def __init__(self, config: CacheGuardConfig) -> None:
        self.config = config

    @abstractmethod
    def get_provider(self) -> Provider:
        """Return the provider enum value."""
        ...

    def intercept_request(
        self, kwargs: dict[str, Any], session: SessionState,
    ) -> dict[str, Any]:
        """Prepare a live request, including routing and cache provisioning."""
        return self.prepare_to_send(self.prepare_request(kwargs, session), session)

    @abstractmethod
    def prepare_request(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        """Apply local prompt transforms without changing the input or session."""
        ...

    def prepare_to_send(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        """Apply any live-only routing or provider operations to a prepared request."""
        return kwargs

    async def prepare_to_send_async(self, kwargs: dict[str, Any], session: SessionState) -> dict[str, Any]:
        """Prepare an async send, keeping synchronous provider work off the event loop."""
        return await asyncio.to_thread(self.prepare_to_send, kwargs, session)

    @abstractmethod
    def extract_metrics(self, response: Any, model: str) -> CacheMetrics:
        """Parse the API response to extract cache performance metrics."""
        ...

    @abstractmethod
    def extract_request_parts(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Extract system, tools, messages from provider-specific kwargs.

        Returns a dict with keys: 'system', 'tools', 'messages', 'model'.
        """
        ...

    @abstractmethod
    def get_min_cache_tokens(self, model: str) -> int:
        """Return the minimum token count for caching to apply."""
        ...
