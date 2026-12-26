"""CLI for the annotated evaluation harness."""

from __future__ import annotations

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path

from .cases import load_cases, validate_split
from .runner import run_evaluation, write_result


def main() -> None:
    parser = argparse.ArgumentParser(prog="mmia-eval")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--provider", choices=["replay", "ollama", "openai"], default="replay")
    parser.add_argument(
        "--retrieval-modes",
        nargs="+",
        choices=["hybrid", "bm25", "dense"],
        default=["hybrid", "bm25", "dense"],
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    cases = load_cases(args.dataset_dir / f"{args.split}.jsonl")
    validate_split(cases, args.split)
    result = asyncio.run(
        run_evaluation(
            cases,
            provider_name=args.provider,
            retrieval_modes=tuple(dict.fromkeys(args.retrieval_modes)),
        )
    )
    output = args.output or (
        args.dataset_dir
        / "results"
        / f"{args.split}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    write_result(result, output)
    print(f"Evaluated {result['case_count']} {args.split} cases with {result['provider']}.")
    print(f"Results: {output}")
    for strategy, details in result["strategies"].items():
        metrics = details["metrics"]
        if strategy == "baseline_a_return_over_5pct":
            scores = metrics["anomaly_detection"]
            print(
                f"  {strategy}: accuracy={scores['accuracy']:.3f}, "
                f"precision={scores['precision']:.3f}, recall={scores['recall']:.3f}"
            )
        else:
            scores = metrics["classification"]
            print(
                f"  {strategy}: accuracy={scores['accuracy']:.3f}, "
                f"macro_f1={scores['macro_f1']:.3f}, errors={scores['error_count']}"
            )
