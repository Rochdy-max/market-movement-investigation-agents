"""Daily evidence-backed report exporter (JSON + Markdown)."""

from __future__ import annotations

from pathlib import Path

from ..schemas import DailyReport


def render_markdown(report: DailyReport) -> str:
    lines = [
        f"# Daily Market Movement Investigation Report — {report.as_of_date.isoformat()}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Provider / Model:** `{report.provider}` / `{report.model}`",
        f"- **Portfolio size:** {report.portfolio_size} | **Anomalies investigated:** {report.anomalies_detected}",
        f"- **Latency:** {report.total_latency_ms:.1f} ms | **Tokens:** {report.total_prompt_tokens} in / {report.total_completion_tokens} out | **Est. cost:** {report.estimated_cost_usd:.6f} USD",
        f"- **Trace file:** `{report.trace_path}`",
        "",
        "---",
        "",
    ]
    if not report.investigations:
        lines.append("No anomalies detected on this date.")
        return "\n".join(lines) + "\n"

    for note in report.investigations:
        grounding_ok = note.grounding_audit.passed if note.grounding_audit else False
        lines.extend(
            [
                f"## {note.ticker} — `{note.root_cause.value}` (confidence {note.confidence:.2f})",
                "",
                note.summary,
                "",
                f"- **Synthesis:** `{note.synthesis_mode}` | **Status:** `{note.status}` | **Grounding passed:** `{grounding_ok}` | **Review:** `{note.review_status.value}`",
            ]
        )
        if note.cited_doc_ids:
            lines.append(f"- **Citations:** {', '.join(f'`{cid}`' for cid in note.cited_doc_ids)}")
        if note.uncertainty_note:
            lines.append(f"- **Uncertainty / Note:** {note.uncertainty_note}")
        lines.append("")
    return "\n".join(lines) + "\n"


def export_report(report: DailyReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"report_{report.as_of_date.isoformat()}_{report.run_id[:8]}"
    json_path = output_dir / f"{stem}.json"
    md_path = output_dir / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
