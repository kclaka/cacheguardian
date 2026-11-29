from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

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
