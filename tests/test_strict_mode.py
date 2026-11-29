from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

import cacheguardian


class AnthropicClient:
    def __init__(self, create, stream=None):
        self.messages = SimpleNamespace(create=create)
        if stream is not None:
            self.messages.stream = stream


class AsyncAnthropicClient(AnthropicClient):
    pass


def request(*texts, system="Rules"):
    return {
        "model": "claude-sonnet-4-6",
        "system": system,
        "messages": [{"role": "user", "content": text} for text in texts],
    }


def test_strict_mode_checks_accepted_history_and_allows_independent_sessions():
    send = Mock(return_value=SimpleNamespace())
    client = cacheguardian.wrap(AnthropicClient(send), strict_mode=True)
    client.messages.create(**request("first"))
    client.messages.create(**request("first", "second"))
    client.messages.create(**request("first", "second"))

    changed = request("edited", "second")
    assert cacheguardian.dry_run(client, **changed).warnings
    with pytest.raises(cacheguardian.CacheBreakError, match=r"message\[0\]") as exc:
        client.messages.create(**changed)

    assert exc.value.warnings[0].divergence.segment_label == "message[0]"
    assert send.call_count == 3
    session, = client._cacheguardian_state.sessions.active_sessions
    assert session.request_count == 3
    client.messages.create(**request("first", "second", "third"))
    client.messages.create(**request("different history", system="Other rules"))
    assert send.call_count == 5


def test_default_mode_allows_a_divergent_request():
    send = Mock(return_value=SimpleNamespace())
    client = cacheguardian.wrap(AnthropicClient(send))
    client.messages.create(**request("first"))
    client.messages.create(**request("changed"))
    assert send.call_count == 2


async def test_async_rejection_does_not_send_or_replace_history():
    send = AsyncMock(side_effect=[RuntimeError("provider unavailable"), SimpleNamespace(), SimpleNamespace()])
    client = cacheguardian.wrap(AsyncAnthropicClient(send), strict_mode=True)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await client.messages.create(**request("failed"))
    await client.messages.create(**request("accepted"))
    with pytest.raises(cacheguardian.CacheBreakError):
        await client.messages.create(**request("changed"))
    await client.messages.create(**request("accepted", "next"))
    assert send.await_count == 3


def test_strict_gemini_rejection_precedes_cache_creation(monkeypatch):
    class GenAIClient:
        pass

    sdk = GenAIClient()
    send = Mock(return_value=SimpleNamespace())
    sdk.models = SimpleNamespace(generate_content=send)
    client = cacheguardian.wrap(sdk, strict_mode=True, gemini_explicit_threshold=1024)
    state = client._cacheguardian_state
    create_cache = Mock(return_value="cachedContents/test")
    monkeypatch.setattr(state.provider, "_create_explicit_cache", create_cache)
    kwargs = {"model": "gemini-2.5-flash", "system_instruction": "rules " * 1500}
    for _ in range(3):
        client.models.generate_content(**kwargs, contents=[{"role": "user", "parts": [{"text": "hello"}]}])
    session, = state.sessions.active_sessions
    now = datetime.now()
    session.request_timestamps = [now - timedelta(seconds=n) for n in (2, 1, 0)]

    with pytest.raises(cacheguardian.CacheBreakError, match=r"message\[0\]"):
        client.models.generate_content(**kwargs, contents=[{"role": "user", "parts": [{"text": "changed"}]}])
    create_cache.assert_not_called()
    assert send.call_count == 3


def test_strict_sync_stream_tracks_only_opened_streams():
    manager = MagicMock()
    manager.__enter__.return_value = object()
    start = Mock(return_value=manager)
    client = cacheguardian.wrap(AnthropicClient(Mock(), start), strict_mode=True)
    client.messages.stream(**request("never opened"))
    manager.__enter__.side_effect = RuntimeError("stream failed")
    with pytest.raises(RuntimeError, match="stream failed"), client.messages.stream(**request("failed")):
        pass
    manager.__enter__.side_effect = None
    with client.messages.stream(**request("accepted")) as stream:
        assert stream is manager.__enter__.return_value
    with pytest.raises(cacheguardian.CacheBreakError), client.messages.stream(**request("changed")):
        pass
    assert start.call_count == 2
    assert manager.__exit__.call_count == 1
    assert cacheguardian.usage(client).totals.request_count == 1


async def test_strict_async_stream_preserves_the_sdk_context_manager_protocol():
    manager = MagicMock()
    manager.__aenter__.return_value = object()
    start = Mock(return_value=manager)
    client = cacheguardian.wrap(AsyncAnthropicClient(AsyncMock(), start), strict_mode=True)
    async with client.messages.stream(**request("accepted")) as stream:
        assert stream is manager.__aenter__.return_value
    with pytest.raises(cacheguardian.CacheBreakError):
        async with client.messages.stream(**request("changed")):
            pass
    start.assert_called_once()
    manager.__aexit__.assert_awaited_once()
    assert cacheguardian.usage(client).totals.request_count == 1
