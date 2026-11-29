import asyncio
import json
from datetime import datetime, timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import cacheguardian
from cacheguardian.persistence.cache_registry import CacheRegistry


genai = pytest.importorskip("google.genai")
types = genai.types

MODEL = "gemini-2.5-flash"
NAME = "cachedContents/native"
HISTORY = {"role": "user", "parts": [{"text": "source material " * 500}]}


def request(question):
    return {"model": MODEL, "contents": [HISTORY, {"role": "user", "parts": [{"text": question}]}],
            "config": {"system_instruction": "answer briefly", "temperature": 0}}


def set_intervals(state):
    session, = state.sessions.active_sessions
    now = datetime.now()
    session.request_timestamps = [now - timedelta(seconds=n) for n in (2, 1, 0)]
    return session


@pytest.fixture
async def sdk_and_calls():
    if "httpx_async_client" not in types.HttpOptions.model_fields:
        pytest.skip("This SDK version has no injectable async HTTP client")
    try:
        import httpx as http
    except ImportError:
        import httpx2 as http

    loop = asyncio.get_running_loop()
    calls = []

    def respond(transport, req):
        path = req.url.path
        body = json.loads(req.content) if req.content else {}
        calls.append((transport, req.method, path, body))
        if path.endswith(":generateContent"):
            return http.Response(200, json={"usageMetadata": {"promptTokenCount": 100}})
        if path.endswith("/cachedContents") and req.method == "POST":
            return http.Response(200, json={"name": NAME, "model": "models/" + MODEL})
        if path.endswith("/" + NAME) and req.method == "DELETE":
            return http.Response(200, json={})
        raise AssertionError((req.method, path))

    async def async_response(req):
        assert asyncio.get_running_loop() is loop
        return respond("async", req)

    with http.Client(transport=http.MockTransport(lambda req: respond("sync", req))) as sync_http:
        async with http.AsyncClient(transport=http.MockTransport(async_response)) as async_http:
            options = types.HttpOptions(httpx_client=sync_http, httpx_async_client=async_http)
            with genai.Client(api_key="test", http_options=options) as sdk:
                async with sdk.aio:
                    yield sdk, calls


@pytest.mark.parametrize("wrap_parent_first", [True, False])
async def test_sdk_parent_and_aio_share_an_async_cache_on_the_wire(tmp_path, sdk_and_calls, wrap_parent_first):
    sdk, calls = sdk_and_calls
    aio = sdk.aio
    wrapped = cacheguardian.wrap(sdk if wrap_parent_first else aio, gemini_explicit_threshold=1024)
    state = wrapped._cacheguardian_state
    registry = CacheRegistry(str(tmp_path / "registry.json"))
    state.provider._registry = registry
    for _ in range(3):
        if wrap_parent_first:
            await asyncio.to_thread(sdk.models.generate_content, **request("first"))
        else:
            await aio.models.generate_content(**request("first"))
    session = set_intervals(state)
    cacheguardian.dry_run(aio, **request("new"))
    assert len(calls) == 3
    await aio.models.generate_content(**request("new"))
    transport, method, path, cached = calls[3]
    assert (transport, method) == ("async", "POST") and path.endswith("/cachedContents")
    assert cached["contents"] == [HISTORY] and cached["ttl"] == "300s"
    assert cached["systemInstruction"]["parts"] == [{"text": "answer briefly"}]
    wire = calls[4][3]
    assert wire["cachedContent"] == NAME and "systemInstruction" not in wire
    assert wire["contents"] == request("new")["contents"][1:]
    assert wire["generationConfig"]["temperature"] == 0
    assert session.last_request_kwargs == request("new")
    assert [entry["cache_name"] for entry in registry.get_all()] == [NAME]

    cacheguardian.wrap(sdk)
    cacheguardian.wrap(aio)
    assert sdk._cacheguardian_state is aio._cacheguardian_state is state
    await asyncio.to_thread(sdk.models.generate_content, **request("sync follow-up"))
    assert calls[-1][0] == "sync" and calls[-1][3]["cachedContent"] == NAME
    assert len(calls) == 6 and session.request_count == 5
    changed = request("different")
    changed["contents"] = [{"role": "user", "parts": [{"text": "other source"}]}]
    await aio.models.generate_content(**changed)
    assert "cachedContent" not in calls[-1][3] and calls[-1][3]["contents"] == changed["contents"]
    await aio.models.generate_content(model=MODEL, contents="caller", config={"cached_content": "cachedContents/user"})
    assert calls[-1][3]["cachedContent"] == "cachedContents/user"

    assert await state.provider.cleanup_stale_caches_async(max_age_hours=0) == 1
    assert calls[-1][:2] == ("async", "DELETE") and registry.count == 0
    await aio.models.generate_content(**request("after cleanup"))
    assert "cachedContent" not in calls[-1][3]


class AsyncGenAIClient:
    def __init__(self):
        self.models = SimpleNamespace(generate_content=AsyncMock(return_value=types.GenerateContentResponse()))
        self.caches = SimpleNamespace(create=AsyncMock(), delete=AsyncMock())


async def warm_async(sdk, tmp_path, **options):
    client = cacheguardian.wrap(sdk, gemini_explicit_threshold=1024, **options)
    state = client._cacheguardian_state
    state.provider._registry = CacheRegistry(str(tmp_path / "registry.json"))
    for _ in range(3):
        await client.models.generate_content(**request("first"))
    return client, set_intervals(state)


async def test_inflight_cancellation_and_failed_promotion_can_retry(tmp_path):
    sdk = AsyncGenAIClient()
    generate = sdk.models.generate_content
    client, session = await warm_async(sdk, tmp_path)
    started = asyncio.Event()

    async def pause(**kwargs):
        started.set()
        await asyncio.Future()

    sdk.caches.create.side_effect = pause
    task = asyncio.create_task(client.models.generate_content(**request("pending")))
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        await asyncio.wait_for(client.models.generate_content(**request("concurrent")), timeout=5)
        assert generate.await_args.kwargs == request("concurrent")
        sdk.caches.create.assert_awaited_once()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert session.request_count == 4 and session.gemini_cache_binding is None
    sdk.caches.create.side_effect = [RuntimeError("offline"), SimpleNamespace(name=None), SimpleNamespace(name=NAME)]
    for text in ("failed", "no name"):
        await client.models.generate_content(**request(text))
        assert generate.await_args.kwargs == request(text)
        assert session.gemini_cache_binding is None
    await client.models.generate_content(**request("retry"))
    assert generate.await_args.kwargs["config"]["cached_content"] == NAME
    await client.models.generate_content(**request("reuse"))
    assert sdk.caches.create.await_count == 4
    assert client._cacheguardian_state.provider._registry.count == 1


async def test_native_cleanup_retains_failed_deletions_for_retry(tmp_path):
    from google.genai.errors import ClientError

    sdk = AsyncGenAIClient()
    state = cacheguardian.wrap(sdk)._cacheguardian_state
    registry = CacheRegistry(str(tmp_path / "registry.json"))
    state.provider._registry = registry
    for name in ("cachedContents/a", "cachedContents/b"):
        registry.add(name, MODEL, "session", 300)
    expired = ClientError(404, {"error": {"message": "cache no longer exists"}})
    sdk.caches.delete.side_effect = [RuntimeError("unavailable"), None, expired]
    assert state.provider.cleanup_stale_caches(max_age_hours=0) == 0
    sdk.caches.delete.assert_not_called()
    assert await state.provider.cleanup_stale_caches_async(max_age_hours=0) == 1
    assert [entry["cache_name"] for entry in registry.get_all()] == ["cachedContents/a"]
    assert await state.provider.cleanup_stale_caches_async(max_age_hours=0) == 1
    assert [call.kwargs["name"] for call in sdk.caches.delete.await_args_list] == [
        "cachedContents/a", "cachedContents/b", "cachedContents/a",
    ]
    assert CacheRegistry(str(tmp_path / "registry.json")).count == 0


async def test_cancellation_after_allocation_keeps_the_cache_for_reuse(tmp_path, monkeypatch):
    sdk = AsyncGenAIClient()
    sdk.caches.create.return_value = SimpleNamespace(name=NAME)
    client, session = await warm_async(sdk, tmp_path)
    registry = client._cacheguardian_state.provider._registry
    loop = asyncio.get_running_loop()
    writing, release = asyncio.Event(), Event()
    add = registry.add

    def slow_write(*args):
        loop.call_soon_threadsafe(writing.set)
        assert release.wait(timeout=5)
        add(*args)

    monkeypatch.setattr(registry, "add", slow_write)
    task = asyncio.create_task(client.models.generate_content(**request("cancelled")))
    try:
        await asyncio.wait_for(writing.wait(), timeout=5)
        task.cancel()
        await asyncio.wait_for(client.models.generate_content(**request("concurrent")), timeout=5)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.request_count == 4 and session.gemini_cache_binding.name == NAME
    assert NAME in CacheRegistry(str(tmp_path / "registry.json"))
    await client.models.generate_content(**request("retry"))
    sdk.caches.create.assert_awaited_once()


async def test_strict_rejection_precedes_native_cache_creation(tmp_path):
    sdk = AsyncGenAIClient()
    generate = sdk.models.generate_content
    client, session = await warm_async(sdk, tmp_path, strict_mode=True)
    with pytest.raises(cacheguardian.CacheBreakError):
        await client.models.generate_content(**request("edited"))
    sdk.caches.create.assert_not_called()
    assert generate.await_count == session.request_count == 3
