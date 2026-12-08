#!/usr/bin/env python3
"""Summarize the Day 5 run: tables, paired tests, and figures (no API calls)."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_robustness.day5_summary import summarize_day5

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=str(ROOT / "results" / "runs" / "day5"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "day5"))
    args = parser.parse_args()
    result = summarize_day5(Path(args.runs_dir), Path(args.out_dir))
    for test in result["tests"]:
        print(
            f"{test['comparison']} [{test['outcome']}]: "
            f"{test['left_count']} vs {test['right_count']} of {test['n_questions']}, "
            f"exact McNemar p={test['exact_mcnemar_p']}"
        )
    print(result["manifest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
