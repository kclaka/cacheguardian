from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import cacheguardian
from cacheguardian.persistence.cache_registry import CacheRegistry

types = pytest.importorskip("google.genai.types")


def turn(text, role="user"):
    return {"role": role, "parts": [{"text": text}]}


@pytest.fixture
def wrapped(tmp_path):
    class GenAIClient:
        pass

    sdk = GenAIClient()
    send = Mock(return_value=types.GenerateContentResponse())
    create = Mock(return_value=SimpleNamespace(name="cachedContents/shared"))
    sdk.models = SimpleNamespace(generate_content=send)
    sdk.caches = SimpleNamespace(create=create)
    client = cacheguardian.wrap(sdk, gemini_explicit_threshold=1024)
    client._cacheguardian_state.provider._registry = CacheRegistry(str(tmp_path / "registry.json"))
    return client, create, send


def warm(client, **kwargs):
    for _ in range(3):
        client.models.generate_content(**kwargs)
    session, = client._cacheguardian_state.sessions.active_sessions
    now = datetime.now()
    session.request_timestamps = [now - timedelta(seconds=n) for n in (2, 1, 0)]
    return session


def test_cache_contains_only_verified_history_and_wire_sends_only_the_suffix(wrapped):
    client, create, send = wrapped
    shared = turn("reference material " * 600)
    first = {"model": "gemini-2.5-flash", "contents": [shared, turn("first question")],
             "config": {"system_instruction": "answer briefly", "temperature": 0}}
    session = warm(client, **first)
    current = {**first, "contents": [shared, turn("new question")]}
    client.models.generate_content(**current)
    cached = create.call_args.kwargs["config"]
    assert cached.system_instruction == "answer briefly"
    assert [item.model_dump(exclude_none=True) for item in cached.contents] == [shared]
    assert send.call_args.kwargs["contents"] == current["contents"][1:]
    assert send.call_args.kwargs["config"] == {"cached_content": "cachedContents/shared", "temperature": 0}
    assert session.last_request_kwargs["contents"] == current["contents"]
    assert cacheguardian.dry_run(client, **current).would_hit_cache

    for changed in ([turn("different document"), turn("hello")], [shared], [turn(shared["parts"][0]["text"], "model"), turn("hello")]):
        client.models.generate_content(**{**first, "contents": changed})
        assert send.call_args.kwargs["contents"] == changed
        assert "cached_content" not in send.call_args.kwargs["config"]
    extended = [shared, turn("answer", "model"), turn("follow-up")]
    client.models.generate_content(**{**first, "contents": extended})
    assert send.call_args.kwargs["contents"] == extended[1:]
    assert send.call_args.kwargs["config"]["cached_content"] == "cachedContents/shared"
    create.assert_called_once()


def test_system_only_cache_checks_exact_text_tools_and_caller_cache(wrapped):
    client, create, send = wrapped
    system = "long system " * 600
    config = {"system_instruction": system, "tools": [{"function_declarations": [{"name": "lookup"}]}],
              "tool_config": {"function_calling_config": {"mode": "AUTO"}}}
    request = {"model": "gemini-2.5-flash", "config": config, "contents": "question"}
    warm(client, **request)
    client.models.generate_content(**request)
    cached = create.call_args.kwargs["config"]
    assert cached.contents is None
    assert cached.tools[0].function_declarations[0].name == "lookup"
    assert cached.tool_config.function_calling_config.mode == "AUTO"
    assert send.call_args.kwargs["config"] == {"cached_content": "cachedContents/shared"}
    assert send.call_args.kwargs["contents"] == "question"
    for change in ({"system_instruction": " " + system}, {"tools": []}, {"tool_config": {}},
                   {"cachedContent": "cachedContents/caller"}):
        changed = {**config, **change}
        client.models.generate_content(**{**request, "config": changed})
        assert send.call_args.kwargs["config"] == changed
    create.assert_called_once()


def test_short_shared_prefix_and_large_new_question_do_not_trigger_promotion(wrapped):
    client, create, send = wrapped
    request = {"model": "gemini-2.5-flash", "contents": [turn("small"), turn("question")]}
    warm(client, **request)
    contents = [turn("small"), turn("new " * 5000)]
    client.models.generate_content(**{**request, "contents": contents})
    create.assert_not_called()
    assert send.call_args.kwargs["contents"] == contents


def test_expired_binding_cannot_supply_a_cache_id(wrapped):
    from dataclasses import replace

    client, create, send = wrapped
    request = {"model": "gemini-2.5-flash", "contents": "question",
               "config": {"system_instruction": "rules " * 1300}}
    session = warm(client, **request)
    client.models.generate_content(**request)
    session.gemini_cache_binding = replace(session.gemini_cache_binding, expires_at=0)
    create.side_effect = RuntimeError("expired cache could not be recreated")
    client.models.generate_content(**request)
    assert send.call_args.kwargs == request
    assert session.gemini_cache_binding is None


def test_overlapping_promotion_and_provider_failure_keep_the_original_request(wrapped):
    client, create, send = wrapped
    request = {"model": "gemini-2.5-flash", "contents": "question",
               "config": {"system_instruction": "rules " * 1300}}
    session = warm(client, **request)
    started, release = Event(), Event()

    def fail(**kwargs):
        started.set()
        assert release.wait(5)
        raise RuntimeError("cache unavailable")

    create.side_effect = fail
    with ThreadPoolExecutor(max_workers=1) as workers:
        pending = workers.submit(client.models.generate_content, **request)
        try:
            assert started.wait(5)
            client.models.generate_content(**request)
            assert send.call_args.kwargs == request
        finally:
            release.set()
        pending.result(timeout=5)
    create.assert_called_once()
    assert send.call_args.kwargs == request
    assert session.gemini_cache_binding is None
    create.side_effect = None
    client.models.generate_content(**request)
    assert send.call_args.kwargs["config"]["cached_content"] == "cachedContents/shared"
