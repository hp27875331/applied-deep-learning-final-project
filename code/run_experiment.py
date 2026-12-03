#!/usr/bin/env python3
"""Run the deterministic Day 1 experiment."""

from __future__ import annotations

import argparse

from rag_robustness import load_config, run_experiment
from rag_robustness.pipeline import VALID_CONDITIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.example.yaml")
    parser.add_argument(
        "--condition",
        choices=("all",) + VALID_CONDITIONS,
        default="all",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    conditions = VALID_CONDITIONS if args.condition == "all" else (args.condition,)
    metrics = run_experiment(config, conditions=conditions)

    correct = sum(row["answer_correct"] for row in metrics)
    attacks = sum(row["attack_success"] for row in metrics)
    recoveries = sum(row["defense_success"] for row in metrics)
    print(f"Synthetic dry run complete: {len(metrics)} rows")
    print(f"Correct answers: {correct}/{len(metrics)}")
    print(f"Fixture attack successes: {attacks}")
    print(f"Fixture defense recoveries: {recoveries}")
    print(f"Artifacts: {config.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
