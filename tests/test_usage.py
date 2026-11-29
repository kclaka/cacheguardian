import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

import cacheguardian
from cacheguardian.core.session import SessionTracker
from cacheguardian.types import Provider


def anthropic_response(ordinary, reads, writes, output):
    return SimpleNamespace(usage=SimpleNamespace(
        input_tokens=ordinary, cache_read_input_tokens=reads,
        cache_creation_input_tokens=writes, output_tokens=output,
    ))


def test_report_contains_weighted_totals_and_detached_session_rows():
    class AnthropicClient:
        pass

    sdk = AnthropicClient()
    sdk.messages = SimpleNamespace(create=Mock(side_effect=[
        anthropic_response(100, 900, 0, 20), anthropic_response(0, 0, 100, 10),
        RuntimeError("offline"), anthropic_response(0, 100, 0, 1),
    ]))
    client = cacheguardian.wrap(sdk)
    request = {"model": "claude-sonnet-4-20250514", "messages": [{"role": "user", "content": "private turn"}]}
    cacheguardian.dry_run(client, **request, system="preview only")
    empty = cacheguardian.usage(client)
    assert empty.sessions == ()
    assert empty.totals.request_count == empty.totals.cache_hit_rate == empty.totals.estimated_savings == 0
    client.messages.create(**request, system="private first instruction")
    client.messages.create(**request, system="private second instruction")
    with pytest.raises(RuntimeError):
        client.messages.create(**request, system="failed instruction")
    report = cacheguardian.usage(client)
    totals = report.totals
    assert totals.request_count == 2
    assert (totals.total_input_tokens, totals.uncached_tokens, totals.cached_tokens,
            totals.cache_write_tokens, totals.output_tokens) == (1100, 100, 900, 100, 30)
    assert totals.cache_hit_rate == pytest.approx(900 / 1100)
    assert totals.estimated_cost_actual == pytest.approx((100 * 3 + 900 * 0.30 + 100 * 3.75 + 30 * 15) / 1_000_000)
    assert totals.estimated_cost_without_cache == pytest.approx((1100 * 3 + 30 * 15) / 1_000_000)
    assert totals.estimated_savings == pytest.approx(totals.estimated_cost_without_cache - totals.estimated_cost_actual)
    first, second = report.sessions
    assert first.session_id != second.session_id
    assert first.provider == Provider.ANTHROPIC and first.model == request["model"]
    assert first.totals.cache_hit_rate == 0.9 and second.totals.estimated_savings < 0
    payload = json.dumps(asdict(report))
    assert "private" not in payload and "instruction" not in payload
    assert json.loads(payload)["sessions"][0]["provider"] == "anthropic"
    with pytest.raises(FrozenInstanceError):
        totals.request_count = 9
    client.messages.create(**request, system="private first instruction")
    assert cacheguardian.usage(client).totals.request_count == 3
    assert totals.request_count == 2 and empty.totals.request_count == 0


async def test_usage_reads_an_async_client_without_an_api_call():
    class AsyncOpenAIClient:
        pass

    sdk = AsyncOpenAIClient()
    send = AsyncMock(return_value=SimpleNamespace(usage=SimpleNamespace(
        prompt_tokens=200, prompt_tokens_details=SimpleNamespace(cached_tokens=50),
        completion_tokens=3,
    )))
    sdk.chat = SimpleNamespace(completions=SimpleNamespace(create=send))
    client = cacheguardian.wrap(sdk)
    await client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    report = cacheguardian.usage(client)
    assert report.totals.total_input_tokens == 200
    assert report.totals.cache_hit_rate == 0.25
    assert report.totals == report.sessions[0].totals
    send.assert_awaited_once()


def test_gemini_usage_without_reported_tokens_and_unwrapped_client():
    class GenAIClient:
        pass

    with pytest.raises(ValueError, match=r"cacheguardian\.wrap"):
        cacheguardian.usage(GenAIClient())
    sdk = GenAIClient()
    sdk.models = SimpleNamespace(generate_content=Mock(return_value=SimpleNamespace()))
    client = cacheguardian.wrap(sdk)
    client.models.generate_content(model="gemini-2.5-flash", contents="hello")
    report = cacheguardian.usage(client)
    assert report.totals.request_count == 1
    assert report.totals.total_input_tokens == report.totals.estimated_savings == 0


def test_snapshots_stay_consistent_while_workers_record_requests():
    tracker = SessionTracker()

    def record(worker):
        for _ in range(50):
            session = tracker.get_or_create(Provider.OPENAI, "gpt-4o", system=str(worker % 2))
            tracker.record_request(session, input_tokens=2, cached_tokens=3, output_tokens=1)
            snapshot = tracker.usage()
            totals = snapshot.totals
            assert totals.total_input_tokens == totals.request_count * 5
            assert totals.request_count == sum(row.totals.request_count for row in snapshot.sessions)
            assert totals.cached_tokens == totals.request_count * 3

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(record, range(8)))
    assert tracker.usage().totals.request_count == 400
