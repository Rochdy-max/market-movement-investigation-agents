import json
from unittest.mock import AsyncMock, Mock

import pytest

from mmia.data.snapshot import generate_synthetic_snapshot, load_prices
from mmia.detection.quantitative import compute_anomaly_metrics, decompose_factor_move
from mmia.graph.workflow import build_investigation_graph
from mmia.observability.tracing import Tracer
from mmia.providers.base import LLMResponse


@pytest.fixture
def scenario(tmp_path):
    prices = load_prices(generate_synthetic_snapshot(tmp_path / "snapshot"))
    ticker, day = "SAN.PA", "2023-10-27"
    initial = {
        "ticker": ticker,
        "as_of_date": day,
        "cutoff_ts": day + "T17:35:00+00:00",
        "anomaly": compute_anomaly_metrics(ticker, day, prices, 0.12).model_dump(mode="json"),
    }
    replies = [
        {"ticker": ticker, "as_of_date": day, "status": "clean"},
        decompose_factor_move(ticker, day, prices).model_dump(mode="json"),
        {"results": []},
    ]
    tools = Mock(tool_results=[])
    provider = Mock()
    provider.name = "test"
    tracer = Tracer(tmp_path / "trace.jsonl", "test")
    return initial, replies, tools, provider, tracer


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fault", "market", "news", "quality"])
async def test_short_circuit(scenario, failure):
    state, replies, tools, provider, tracer = scenario
    index = {"quality": 0, "market": 1, "news": 2, "fault": 0}[failure]
    if failure == "fault":
        replies[0]["status"] = "confirmed_fault"
    else:
        replies[index] = TimeoutError("source unavailable")
    tools.invoke = AsyncMock(side_effect=replies)
    result = await build_investigation_graph(tools, provider, tracer).ainvoke(state)
    assert tools.invoke.await_count == index + 1
    provider.generate.assert_not_called()
    assert result["note"]["root_cause"] == (
        "data_quality_problem" if failure == "fault" else "source_failure"
    )
    assert result["visited_nodes"][-1] == "human_review"
    assert result["note"]["review_status"] == "pending_review"


@pytest.mark.asyncio
@pytest.mark.parametrize("corrected", [True, False])
async def test_issuer_requires_citation_and_bounded_revision(scenario, corrected):
    state, replies, tools, provider, tracer = scenario
    tools.invoke = AsyncMock(side_effect=replies)

    def answer(cause):
        return LLMResponse(
            text=json.dumps(
                {
                    "root_cause": cause,
                    "confidence": 0.4,
                    "summary": "No conclusive evidence.",
                    "cited_doc_ids": [],
                }
            ),
            provider="test",
            model="fake",
        )

    provider.generate.side_effect = [
        answer("issuer_event"),
        answer("unexplained_uncertain" if corrected else "issuer_event"),
    ]
    result = await build_investigation_graph(tools, provider, tracer).ainvoke(state)
    assert tools.invoke.await_count == 3
    assert provider.generate.call_count == 2
    assert result["note"]["status"] == ("abstained" if corrected else "unverified")
    assert [
        h["cause"]
        for h in json.loads(provider.generate.call_args.args[1])["specialist_assessments"]
    ] == ["market_effect", "sector_effect", "issuer_event"]
    assert result["visited_nodes"] == [
        "data_quality",
        "market",
        "sector",
        "issuer_news",
        "synthesize",
        "verify_grounding",
        "synthesize",
        "verify_grounding",
        "human_review",
    ]
    assert [e["from"] for e in result["transitions"]] == result["visited_nodes"]
    assert [e["to"] for e in tracer.events if e["event"] == "transition"] == result[
        "visited_nodes"
    ][1:] + ["__end__"]


@pytest.mark.asyncio
async def test_market_direction_alone_is_insufficient(scenario):
    state, replies, tools, provider, tracer = scenario
    replies[1].update(market_component=-0.001, dominant_driver="idiosyncratic")
    tools.invoke = AsyncMock(side_effect=replies)
    provider.generate.return_value = LLMResponse(
        text=json.dumps(
            {"root_cause": "market_effect", "confidence": 0.95, "summary": "Market led."}
        ),
        provider="test",
        model="fake",
    )
    result = await build_investigation_graph(tools, provider, tracer).ainvoke(state)
    assert result["note"]["status"] == "abstained"
    assert result["note"]["root_cause"] == "unexplained_uncertain"
    assert any(e["event"] == "factor_attribution_rejected" for e in tracer.events)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["A change in 2099.", "Profit rose 42%.", "This directly explains the change."]
)
async def test_model_prose_is_checked_in_uncertainty_field(scenario, text):
    state, replies, tools, provider, tracer = scenario
    tools.invoke = AsyncMock(side_effect=replies)
    provider.generate.return_value = LLMResponse(
        text=json.dumps(
            {
                "root_cause": "unexplained_uncertain",
                "confidence": 0.2,
                "summary": "Insufficient evidence.",
                "uncertainty_note": text,
            }
        ),
        provider="test",
        model="fake",
    )
    result = await build_investigation_graph(tools, provider, tracer, max_revisions=0).ainvoke(
        state
    )
    assert result["note"]["status"] == "unverified"
    assert text not in result["note"]["uncertainty_note"]
