"""Command-line interface for Market Movement Investigation Agents."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

from .config import get_settings
from .data.portfolio_db import get_positions, init_portfolio_db, save_report
from .data.snapshot import fetch_yahoo_snapshot, generate_synthetic_snapshot, load_prices
from .detection.quantitative import detect_anomalies
from .graph.workflow import build_investigation_graph
from .mcp.client import connect as mcp_connect
from .mcp.client import list_tools as mcp_list_tools
from .observability.tracing import Tracer, configure_langsmith
from .providers.factory import get_provider
from .providers.replay import RecordingProvider
from .reporting.report_builder import export_report
from .schemas import DailyReport, InvestigationNote
from .tools.registry import ToolRegistry


async def _run_investigation(
    as_of_date: str, provider_name: str | None = None, *, record: bool = False
) -> DailyReport:
    settings = get_settings()
    provider = get_provider(provider_name, settings)
    if record:
        if provider.name != "ollama":
            raise ValueError("Recording requires --provider ollama")
        provider = RecordingProvider(provider, settings.replay_cache_path)
    snap_dir = settings.resolved_snapshot_dir()
    db_path = settings.resolved_portfolio_db()

    run_id = str(uuid.uuid4())
    trace_path = settings.traces_dir / f"trace_{as_of_date}_{run_id[:8]}.jsonl"
    tracer = Tracer(trace_path, run_id)
    tracer.record(
        "run_started",
        as_of_date=as_of_date,
        provider=provider.name,
        model=provider.model,
        snapshot_dir=snap_dir.name,
    )

    positions = get_positions(db_path, as_of_date)
    weights = {p.ticker: p.weight for p in positions}
    prices = load_prices(snap_dir)
    all_metrics = detect_anomalies(as_of_date, prices, weights)
    flagged = [m for m in all_metrics if m.is_anomaly]
    cutoff_ts = f"{as_of_date}T17:35:00+00:00"

    notes: list[InvestigationNote] = []
    total_p = 0
    total_c = 0
    total_cost = 0.0

    t_run = time.perf_counter()
    with configure_langsmith(settings, provider.name, tracer):
        async with mcp_connect(snap_dir, db_path) as client:
            for anomaly in flagged:
                tools = ToolRegistry(
                    client,
                    tracer,
                    max_calls=settings.max_tool_calls,
                    max_retries=settings.max_tool_retries,
                    timeout_seconds=float(settings.request_timeout_seconds),
                )
                graph = build_investigation_graph(
                    tools,
                    provider,
                    tracer,
                    max_revisions=settings.max_revision_loops,
                )
                initial_state = {
                    "ticker": anomaly.ticker,
                    "as_of_date": as_of_date,
                    "cutoff_ts": cutoff_ts,
                    "anomaly": anomaly.model_dump(mode="json"),
                    "news_evidence": [],
                    "revision_count": 0,
                    "max_revisions": settings.max_revision_loops,
                    "revision_feedback": "",
                    "source_error": "",
                    "latency_ms": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "estimated_cost_usd": 0.0,
                    "visited_nodes": [],
                    "transitions": [],
                }
                final_state = await graph.ainvoke(
                    initial_state,
                    config={
                        "recursion_limit": settings.max_graph_steps,
                        "run_name": "Investigate " + anomaly.ticker,
                        "metadata": {"ticker": anomaly.ticker, "date": as_of_date},
                    },
                )
                notes.append(InvestigationNote.model_validate(final_state["note"]))
                total_p += int(final_state.get("prompt_tokens", 0))
                total_c += int(final_state.get("completion_tokens", 0))
                total_cost += float(final_state.get("estimated_cost_usd", 0.0))

    if record:
        provider.save()
    wall_ms = (time.perf_counter() - t_run) * 1000.0
    report = DailyReport(
        run_id=run_id,
        as_of_date=date.fromisoformat(as_of_date),
        provider=provider.name,
        model=provider.model,
        generated_at=datetime.now(UTC).isoformat(),
        portfolio_size=len(positions),
        anomalies_detected=len(flagged),
        investigations=notes,
        total_latency_ms=round(wall_ms, 2),
        total_prompt_tokens=total_p,
        total_completion_tokens=total_c,
        estimated_cost_usd=round(total_cost, 8),
        trace_path=str(trace_path),
    )
    save_report(db_path, report)
    json_path, md_path = export_report(report, settings.reports_dir)
    tracer.record(
        "run_finished",
        anomalies=len(flagged),
        report_json=str(json_path),
        report_md=str(md_path),
        wall_ms=round(wall_ms, 2),
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mmia", description="Market Movement Investigation Agents CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser(
        "init-data", help="Generate offline Euronext snapshot v1 and seed SQLite DB"
    )
    p_init.add_argument("--date", default="2023-10-27", help="Seed portfolio as_of_date")

    p_yf = sub.add_parser(
        "fetch-yahoo", help="Fetch real Euronext prices from Yahoo Finance (P18 loader)"
    )
    p_yf.add_argument(
        "--output", default="data/snapshots/yahoo_v1", help="Output snapshot directory"
    )
    p_yf.add_argument("--start", default="2019-01-02")
    p_yf.add_argument("--end", default="2024-12-31")

    sub.add_parser("list-tools", help="List tools exposed by the stdio MCP server")

    p_det = sub.add_parser("detect", help="Run quantitative anomaly detection (0 LLM)")
    p_det.add_argument("--date", required=True, help="Target date YYYY-MM-DD")

    p_inv = sub.add_parser("investigate", help="Run full MCP + LangGraph investigation")
    p_inv.add_argument("--date", required=True, help="Target date YYYY-MM-DD")
    p_inv.add_argument(
        "--record", action="store_true", help="Record raw Ollama completions for offline replay"
    )
    p_inv.add_argument("--provider", choices=["ollama", "openai", "replay"], default=None)

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "init-data":
        snap_dir = generate_synthetic_snapshot(settings.snapshot_dir)
        init_portfolio_db(settings.portfolio_db_path, as_of_date=args.date)
        print(f"Snapshot created: {snap_dir}")
        print(f"SQLite portfolio seeded: {settings.portfolio_db_path}")
    elif args.command == "fetch-yahoo":
        out = fetch_yahoo_snapshot(Path(args.output), start=args.start, end=args.end)
        print(f"Yahoo snapshot saved: {out}")
    elif args.command == "list-tools":
        tools = asyncio.run(
            mcp_list_tools(settings.resolved_snapshot_dir(), settings.resolved_portfolio_db())
        )
        print(json.dumps(tools, indent=2))
    elif args.command == "detect":
        positions = get_positions(settings.resolved_portfolio_db(), args.date)
        weights = {p.ticker: p.weight for p in positions}
        prices = load_prices(settings.resolved_snapshot_dir())
        metrics = detect_anomalies(args.date, prices, weights)
        flagged = [m.model_dump(mode="json") for m in metrics if m.is_anomaly]
        print(
            json.dumps({"date": args.date, "checked": len(metrics), "anomalies": flagged}, indent=2)
        )
    elif args.command == "investigate":
        report = asyncio.run(_run_investigation(args.date, args.provider, record=args.record))
        print(f"Run {report.run_id} finished: {report.anomalies_detected} anomaly(ies)")
        print(f"Trace: {report.trace_path}")
        for note in report.investigations:
            print(
                f"  - {note.ticker}: {note.root_cause.value} ({note.status}, {note.synthesis_mode}) | {note.summary}"
            )


if __name__ == "__main__":
    main()
