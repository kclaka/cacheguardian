"""Session tracking for cacheguardian."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from threading import Lock
from typing import Any, Optional

from cacheguardian.cache.fingerprint import hash_segment
from cacheguardian.types import Provider, SessionState, SessionUsage, UsageReport, UsageTotals


class SessionTracker:
    """Manages session state across API calls.

    Sessions are identified by a combination of provider + model + system prompt + tools.
    Each session tracks prefix fingerprints, cumulative metrics, and request timing.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._lock = Lock()

    def get_or_create(
        self,
        provider: Provider,
        model: str,
        system: Any = None,
        tools: list[dict[str, Any]] | None = None,
        session_id: str | None = None,
        *,
        persist: bool = True,
    ) -> SessionState:
        """Get an existing session or create a new one.

        If no explicit session_id is provided, one is derived from the
        provider + model + system prompt hash. With persist=False a missing
        session is returned for inspection without being added to the tracker.
        """
        if session_id is None:
            session_id = self._derive_session_id(provider, model, system)

        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = SessionState(
                    session_id=session_id,
                    provider=provider,
                    model=model,
                    system_hash=hash_segment(system) if system else None,
                    tools_hash=hash_segment(tools) if tools else None,
                )
                if persist:
                    self._sessions[session_id] = session
            return session

    def record_request(
        self,
        session: SessionState,
        input_tokens: int = 0,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
        output_tokens: int = 0,
        cost_actual: float = 0.0,
        cost_without_cache: float = 0.0,
    ) -> None:
        """Record metrics from a completed API call."""
        with self._lock:
            now = datetime.now()
            session.request_count += 1
            session.last_request_at = now
            session.request_timestamps.append(now)

            session.total_input_tokens += input_tokens
            session.total_cached_tokens += cached_tokens
            session.total_cache_write_tokens += cache_write_tokens
            session.total_output_tokens += output_tokens
            session.total_cost_actual += cost_actual
            session.total_cost_without_cache += cost_without_cache
            session.total_savings += cost_without_cache - cost_actual

    def usage(self) -> UsageReport:
        """Snapshot completed requests under the same lock used to record them."""
        with self._lock:
            recorded = [s for s in self._sessions.values() if s.request_count]
            return UsageReport(
                totals=_usage_totals(recorded),
                sessions=tuple(
                    SessionUsage(s.session_id, s.provider, s.model, _usage_totals((s,)))
                    for s in recorded
                ),
            )

    def check_model_change(self, session: SessionState, model: str) -> bool:
        """Check if the model changed mid-session."""
        if session.model != model:
            return True
        return False

    def check_system_change(self, session: SessionState, system: Any) -> bool:
        """Check if the system prompt changed mid-session."""
        if system is None:
            return False
        current_hash = hash_segment(system)
        if session.system_hash is not None and session.system_hash != current_hash:
            return True
        return False

    def check_tools_change(self, session: SessionState, tools: list[dict[str, Any]] | None) -> bool:
        """Check if tools changed mid-session (ignoring order, checking schema)."""
        if tools is None:
            return False
        # Sort tools before hashing so order changes don't trigger false positives
        sorted_tools = sorted(tools, key=lambda t: t.get("name", ""))
        current_hash = hash_segment(sorted_tools)
        if session.tools_hash is not None and session.tools_hash != current_hash:
            return True
        return False

    def update_hashes(
        self, session: SessionState, system: Any = None, tools: list[dict[str, Any]] | None = None,
    ) -> None:
        """Update stored hashes after a successful request."""
        if system is not None:
            session.system_hash = hash_segment(system)
        if tools is not None:
            sorted_tools = sorted(tools, key=lambda t: t.get("name", ""))
            session.tools_hash = hash_segment(sorted_tools)

    def get_session(self, session_id: str) -> SessionState | None:
        with self._lock:
            return self._sessions.get(session_id)

    def remove_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    @property
    def active_sessions(self) -> list[SessionState]:
        with self._lock:
            return list(self._sessions.values())

    def _derive_session_id(self, provider: Provider, model: str, system: Any) -> str:
        """Derive a session ID from provider + model + system prompt."""
        parts = [provider.value, model]
        if system:
            parts.append(hash_segment(system))
        raw = ":".join(parts)
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _usage_totals(sessions: Sequence[SessionState]) -> UsageTotals:
    # SessionState stores ordinary input, reads and writes in separate counters.
    uncached = sum(s.total_input_tokens for s in sessions)
    cached = sum(s.total_cached_tokens for s in sessions)
    writes = sum(s.total_cache_write_tokens for s in sessions)
    total_input = uncached + cached + writes
    return UsageTotals(
        request_count=sum(s.request_count for s in sessions),
        total_input_tokens=total_input,
        cached_tokens=cached,
        cache_write_tokens=writes,
        uncached_tokens=uncached,
        output_tokens=sum(s.total_output_tokens for s in sessions),
        cache_hit_rate=cached / total_input if total_input else 0.0,
        estimated_cost_actual=sum((s.total_cost_actual for s in sessions), 0.0),
        estimated_cost_without_cache=sum((s.total_cost_without_cache for s in sessions), 0.0),
        estimated_savings=sum((s.total_savings for s in sessions), 0.0),
    )
