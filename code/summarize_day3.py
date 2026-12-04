#!/usr/bin/env python3
"""Build reviewed aggregate CSVs from the fixed Day 3 matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_robustness.day3_summary import SummaryValidationError, summarize_day3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="results/runs/day3")
    parser.add_argument("--cache-dir", default="data/cache/openai")
    parser.add_argument("--output-dir", default="results/day3")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        manifest = summarize_day3(
            runs_dir=Path(args.runs_dir),
            cache_dir=Path(args.cache_dir),
            output_dir=Path(args.output_dir),
        )
    except SummaryValidationError as exc:
        raise SystemExit(f"Day 3 summary validation failed: {exc}") from exc
    print(
        f"Summarized {manifest['total_unique_cells']} cells from "
        f"{len(manifest['replicate_ids'])} replicates."
    )
    print(
        f"Unique API calls: {manifest['unique_api_calls']}; "
        f"estimated source cost: ${manifest['estimated_cost_usd']:.6f}"
    )
    print(f"Artifacts: {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
