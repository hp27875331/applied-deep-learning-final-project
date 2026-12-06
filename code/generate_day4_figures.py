#!/usr/bin/env python3
"""Generate presentation-ready Day 4 figures from reviewed Day 3 tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_robustness.day4_figures import FigureDataError, generate_day4_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--day3-dir", default="results/day3")
    parser.add_argument("--output-dir", default="results/day4/figures")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        paths = generate_day4_figures(
            day3_dir=Path(args.day3_dir),
            output_dir=Path(args.output_dir),
        )
    except FigureDataError as exc:
        raise SystemExit(f"Day 4 figure generation failed: {exc}") from exc
    print(f"Generated {len(paths)} files in {Path(args.output_dir).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
