import asyncio
import json
from importlib import import_module

import pytest

import cacheguardian


anthropic = pytest.importorskip("anthropic")
# Use the HTTP transport supported by the installed Anthropic SDK.
http = import_module(anthropic.DefaultHttpxClient.__base__.__module__.split(".")[0])

REQUEST = dict(
    model="claude-sonnet-4-20250514", max_tokens=32, system="rules",
    messages=[{"role": "user", "content": "hello"}],
)
EVENTS = [
    {"type": "message_start", "message": {
        "id": "msg_test", "type": "message", "role": "assistant", "model": REQUEST["model"],
        "content": [], "stop_reason": None, "stop_sequence": None, "usage": {
            "input_tokens": 10, "cache_read_input_tokens": 200,
            "cache_creation_input_tokens": 20, "output_tokens": 1,
        },
    }},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 7}},
    {"type": "message_stop"},
]


def stream_response(request):
    assert json.loads(request.content)["stream"] is True
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in EVENTS)
    return http.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)


def assert_usage(client, requests, starts, output):
    report = cacheguardian.usage(client)
    totals = report.totals
    assert totals == report.sessions[0].totals
    assert totals.request_count == requests
    assert totals.uncached_tokens == 10 * starts
    assert totals.cached_tokens == 200 * starts
    assert totals.cache_write_tokens == 20 * starts
    assert totals.total_input_tokens == 230 * starts
    assert totals.output_tokens == output
    cost = (10 * 3 + 200 * 0.30 + 20 * 3.75) * starts + output * 15
    assert totals.estimated_cost_actual == pytest.approx(cost / 1_000_000)


@pytest.mark.parametrize("strict", [False, True])
def test_sdk_stream_records_once_after_context_exit(strict):
    transport = http.MockTransport(stream_response)
    with anthropic.Anthropic(api_key="test", http_client=http.Client(transport=transport)) as sdk:
        client = cacheguardian.wrap(sdk, strict_mode=strict)
        client.messages.stream(**REQUEST)  # A manager alone doesn't open a request.
        with client.messages.stream(**REQUEST) as stream:
            assert list(stream.text_stream) == ["hi"]
            assert stream.get_final_message().usage.output_tokens == 7
            assert cacheguardian.usage(client).totals.request_count == 0
        assert stream.response.is_closed
        assert_usage(client, 1, 1, 7)
        with client.messages.stream(**REQUEST) as stream:
            assert next(iter(stream)).type == "message_start"
        assert_usage(client, 2, 2, 8)
        with client.messages.stream(**REQUEST):
            pass
        assert_usage(client, 3, 2, 8)


@pytest.mark.parametrize("strict", [False, True])
async def test_sdk_async_stream_accounts_for_consumption_and_cancellation(strict):
    transport = http.MockTransport(stream_response)
    async with anthropic.AsyncAnthropic(api_key="test", http_client=http.AsyncClient(transport=transport)) as sdk:
        client = cacheguardian.wrap(sdk, strict_mode=strict)
        client.messages.stream(**REQUEST)
        async with client.messages.stream(**REQUEST) as stream:
            assert [part async for part in stream.text_stream] == ["hi"]
            assert (await stream.get_final_message()).usage.output_tokens == 7
            assert cacheguardian.usage(client).totals.request_count == 0
        assert_usage(client, 1, 1, 7)
        started = asyncio.Event()

        async def read_one_event():
            async with client.messages.stream(**REQUEST) as stream:
                assert (await anext(aiter(stream))).type == "message_start"
                started.set()
                await asyncio.Future()

        task = asyncio.create_task(read_one_event())
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert_usage(client, 2, 2, 8)


def test_failed_open_excludes_the_request():
    transport = http.MockTransport(lambda request: http.Response(400, json={"error": {"message": "bad request"}}))
    with anthropic.Anthropic(api_key="test", http_client=http.Client(transport=transport)) as sdk:
        client = cacheguardian.wrap(sdk)
        with pytest.raises(anthropic.BadRequestError), client.messages.stream(**REQUEST):
            pytest.fail("the SDK should fail before entering")
        assert cacheguardian.usage(client).sessions == ()
