from datetime import date
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from mmia.graph.workflow import build_investigation_graph
from mmia.observability.tracing import Tracer
from mmia.schemas import AnomalyMetrics, DataQualityReport, DataQualityStatus, FactorDecomposition


class _FakeTools:
    def __init__(self, dominant_driver: str):
        self.dominant_driver = dominant_driver
        self.calls: list[str] = []
        self.news_modes: list[str] = []
        self.tool_results: list[dict] = []

    async def invoke(self, name: str, arguments: dict) -> dict:
        self.calls.append(name)
        if name == "search_news_snapshot":
            self.news_modes.append(arguments["mode"])
        if name == "check_data_quality":
            result = DataQualityReport(
                ticker="SAN.PA",
                as_of_date=date(2023, 10, 27),
                status=DataQualityStatus.CLEAN,
            ).model_dump(mode="json")
        elif name == "decompose_factor_move":
            result = FactorDecomposition(
                ticker="SAN.PA",
                as_of_date=date(2023, 10, 27),
                total_return=-0.12,
                market_component=-0.02,
                sector_component=-0.01,
                idiosyncratic_residual=-0.09,
                market_return=-0.02,
                sector_peer_return=-0.01,
                dominant_driver=self.dominant_driver,
                contribution_bps=-120.0,
            ).model_dump(mode="json")
        elif name == "search_news_snapshot":
            result = {"results": []}
        else:
            raise AssertionError(f"Unexpected tool call: {name}")
        self.tool_results.append({"tool": name, "result": result})
        return result


class _ReplayProvider:
    name = "replay"
    model = "test"


def _initial_state() -> dict:
    anomaly = AnomalyMetrics(
        ticker="SAN.PA",
        as_of_date=date(2023, 10, 27),
        sector="Healthcare",
        simple_return=-0.12,
        log_return=-0.13,
        market_return=-0.02,
        sector_return=-0.01,
        contribution_bps=-120.0,
        z_vol=2.0,
        z_market_index=0.5,
        z_market_residual=2.0,
        z_bifactor_residual=2.0,
        hampel_score=2.0,
        bounce_back=0.0,
        volume_ratio=2.0,
    )
    return {
        "ticker": "SAN.PA",
        "as_of_date": "2023-10-27",
        "cutoff_ts": "2023-10-27T17:35:00+00:00",
        "anomaly": anomaly.model_dump(mode="json"),
        "news_evidence": [],
        "revision_count": 0,
        "max_revisions": 0,
        "revision_feedback": "",
        "source_error": "",
        "latency_ms": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "estimated_cost_usd": 0.0,
        "visited_nodes": [],
        "transitions": [],
    }


@pytest.mark.parametrize("driver", ["market", "sector"])
async def test_market_and_sector_routes_skip_issuer_news(driver: str, tmp_path: Path):
    tools = _FakeTools(driver)
    graph = build_investigation_graph(
        tools,
        _ReplayProvider(),
        Tracer(tmp_path / "trace.jsonl", "test"),
        max_revisions=0,
    )

    result = await graph.ainvoke(_initial_state())

    assert tools.calls == ["check_data_quality", "decompose_factor_move"]
    edge = next(edge for edge in result["transitions"] if edge["from"] == "market_sector")
    assert edge == {
        "from": "market_sector",
        "to": "synthesize",
        "condition": f"pure_{driver}_driver",
    }


@pytest.mark.parametrize(
    ("decision", "expected_status", "expected_summary"),
    [
        ({"decision": "approved", "comment": "Reviewed by analyst"}, "approved", None),
        (
            {"decision": "edited", "comment": "Clarified", "summary": "Analyst-edited summary"},
            "edited",
            "Analyst-edited summary",
        ),
    ],
)
async def test_hitl_interrupt_resumes_and_records_review(
    tmp_path: Path,
    decision: dict,
    expected_status: str,
    expected_summary: str | None,
):
    tools = _FakeTools("idiosyncratic")
    graph = build_investigation_graph(
        tools,
        _ReplayProvider(),
        Tracer(tmp_path / "trace.jsonl", "test"),
        max_revisions=0,
        enable_hitl=True,
        checkpointer=MemorySaver(),
        retrieval_mode="bm25",
    )
    config = {"configurable": {"thread_id": "review-1"}}

    interrupted = await graph.ainvoke(_initial_state(), config=config)
    assert interrupted["note"]["review_status"] == "pending_review"
    assert interrupted["__interrupt__"][0].value["ticker"] == "SAN.PA"

    resumed = await graph.ainvoke(
        Command(resume=decision),
        config=config,
    )

    assert resumed["note"]["review_status"] == expected_status
    assert resumed["note"]["human_comment"] == decision["comment"]
    assert tools.news_modes == ["bm25"]
    if expected_summary is not None:
        assert resumed["note"]["summary"] == expected_summary
    assert any(edge["condition"] == "review_complete" for edge in resumed["transitions"])


def test_hitl_requires_checkpointer(tmp_path: Path):
    with pytest.raises(ValueError, match="checkpointer is required"):
        build_investigation_graph(
            _FakeTools("market"),
            _ReplayProvider(),
            Tracer(tmp_path / "trace.jsonl", "test"),
            enable_hitl=True,
        )
