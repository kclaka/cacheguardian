from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cacheguardian


class GenAIClient:
    def __init__(self):
        self.models = SimpleNamespace(generate_content=Mock(return_value=SimpleNamespace()))


class OpenAIClient:
    def __init__(self):
        completions = SimpleNamespace(create=Mock(return_value=SimpleNamespace()))
        self.chat = SimpleNamespace(completions=completions)


def test_cold_preview_does_not_register_a_session_or_derive_a_routing_key():
    routing_key = Mock(return_value="route")
    client = cacheguardian.wrap(OpenAIClient(), cache_key_fn=routing_key)
    state = client._cacheguardian_state
    request = {
        "model": "gpt-4o",
        "messages": [{"role": "system", "content": "Be concise. " * 500}],
    }

    first = cacheguardian.dry_run(client, **request)
    second = cacheguardian.dry_run(client, **request)

    assert first == second
    assert not first.would_hit_cache
    assert state.sessions.active_sessions == []
    assert state.l1.session_count == 0
    routing_key.assert_not_called()

    client.chat.completions.create(**request)
    assert cacheguardian.dry_run(client, **request).would_hit_cache
    routing_key.assert_called_once()
    assert state.sessions.active_sessions[0].request_count == 1


def test_preview_of_a_warm_gemini_session_cannot_create_an_explicit_cache(monkeypatch, tmp_path):
    from cacheguardian.persistence.cache_registry import CacheRegistry

    client = cacheguardian.wrap(GenAIClient(), gemini_explicit_threshold=1024)
    state = client._cacheguardian_state
    state.provider._registry = CacheRegistry(str(tmp_path / "registry.json"))
    create_cache = Mock(return_value="cachedContents/test")
    monkeypatch.setattr(state.provider, "_create_explicit_cache", create_cache)
    request = {
        "model": "gemini-2.5-flash",
        "system_instruction": "abcd" * 1500,
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
    }
    for _ in range(3):
        client.models.generate_content(**request)
    session, = state.sessions.active_sessions
    now = datetime.now()
    session.request_timestamps = [now - timedelta(seconds=n) for n in (2, 1, 0)]
    previous = state.l1.get_fingerprint(session.session_id)

    result = cacheguardian.dry_run(client, **request)

    assert result.would_hit_cache
    assert result.warnings == []
    assert state.l1.get_fingerprint(session.session_id) is previous
    assert session.request_count == 3
    assert session.gemini_cache_name is None
    create_cache.assert_not_called()

    client.models.generate_content(**request)
    create_cache.assert_called_once()
    assert session.gemini_cache_name == "cachedContents/test"


def test_preview_prices_only_the_contiguous_reused_prefix():
    class AnthropicClient:
        def __init__(self):
            self.messages = SimpleNamespace(create=Mock(return_value=SimpleNamespace()))

    client = cacheguardian.wrap(AnthropicClient(), auto_fix=False)
    first = {"role": "user", "content": "abcd" * 128}
    appended = {"role": "assistant", "content": "abcd" * 2048}
    request = {"model": "claude-sonnet-4-20250514", "system": "abcd" * 1024, "messages": [first]}
    cold = cacheguardian.dry_run(client, **request)
    assert (cold.estimated_cached_tokens, cold.estimated_uncached_tokens, cold.estimated_savings) == (0, 1152, 0)
    client.messages.create(**request)
    extended = {**request, "messages": [first, appended]}
    result = cacheguardian.dry_run(client, **extended)
    assert result.would_hit_cache
    assert (result.estimated_cached_tokens, result.estimated_uncached_tokens) == (1152, 2048)
    assert result.estimated_savings == pytest.approx(1152 * (3 - 0.30) / 1_000_000)

    client.messages.create(**extended)
    exact = cacheguardian.dry_run(client, **extended)
    assert (exact.estimated_cached_tokens, exact.estimated_uncached_tokens) == (3200, 0)
    edited = {**extended, "messages": [{"role": "user", "content": "new!" * 128}, appended]}
    partial = cacheguardian.dry_run(client, **edited)
    assert not partial.would_hit_cache
    assert partial.warnings
    assert (partial.estimated_cached_tokens, partial.estimated_uncached_tokens) == (1024, 2176)
    shorter = cacheguardian.dry_run(client, **request)
    assert (shorter.estimated_cached_tokens, shorter.estimated_uncached_tokens) == (1152, 0)
    tools_changed = cacheguardian.dry_run(client, **extended, tools=[{"name": "search"}])
    assert tools_changed.estimated_cached_tokens == 0
    assert tools_changed.estimated_savings == 0


def test_openai_system_message_is_priced_once():
    client = cacheguardian.wrap(OpenAIClient(), auto_fix=False)
    system = {"role": "system", "content": "abcd" * 1024}
    request = {"model": "gpt-4o", "messages": [system]}
    client.chat.completions.create(**request)
    result = cacheguardian.dry_run(client, **{**request, "messages": [
        system, {"role": "user", "content": "abcd" * 100},
    ]})
    assert (result.estimated_cached_tokens, result.estimated_uncached_tokens) == (1024, 100)


def test_gemini_counts_plain_strings_and_structured_text_parts():
    client = cacheguardian.wrap(GenAIClient())
    request = {"model": "gemini-2.5-flash", "contents": "abcd" * 1024}
    client.models.generate_content(**request)
    assert cacheguardian.dry_run(client, **request).estimated_cached_tokens == 1024
    first = {"role": "user", "parts": [{"text": "abcd" * 1024}]}
    client.models.generate_content(**{**request, "contents": [first]})
    result = cacheguardian.dry_run(client, **{**request, "contents": [
        first, {"role": "model", "parts": [{"text": "abcd" * 128}]},
    ]})
    assert (result.estimated_cached_tokens, result.estimated_uncached_tokens) == (1024, 128)
