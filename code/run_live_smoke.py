#!/usr/bin/env python3
"""Run one paid, three-condition multi-agent engineering smoke test."""

from __future__ import annotations

import argparse
from pathlib import Path

from rag_robustness.api_check import load_api_settings
from rag_robustness.config import load_config
from rag_robustness.live_runner import run_live_smoke
from rag_robustness.llm_provider import OpenAIJSONProvider
from rag_robustness.pipeline import VALID_CONDITIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.example.yaml")
    parser.add_argument("--question", default="q001")
    parser.add_argument(
        "--condition",
        choices=("all",) + VALID_CONDITIONS,
        default="all",
    )
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    settings = load_api_settings(config.project_root / ".env")
    conditions = VALID_CONDITIONS if args.condition == "all" else (args.condition,)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else config.project_root / "results" / "runs" / f"live_smoke_{args.question}"
    )
    run_config = {
        "mode": "live_engineering_smoke_test",
        "pipeline_version": "live_smoke_v1",
        "question_id": args.question,
        "conditions": list(conditions),
        "calls_per_condition": 4,
        "top_k": config.top_k,
        "model": settings.model,
        "agent_max_output_tokens": settings.agent_max_output_tokens,
        "store_api_responses": False,
        "input_price_per_million": settings.input_price_per_million,
        "output_price_per_million": settings.output_price_per_million,
        "pricing_as_of": settings.pricing_as_of,
        "cost_estimate_is_upper_bound": True,
    }
    print(
        f"Planned calls: {len(conditions)} conditions x 4 agents = "
        f"{len(conditions) * 4}"
    )
    metrics, _ = run_live_smoke(
        config=config,
        provider=OpenAIJSONProvider(settings),
        question_id=args.question,
        conditions=conditions,
        output_dir=output_dir,
        run_config=run_config,
    )

    for row in metrics:
        print(
            f"{row['condition']}: tokens={row['total_tokens']}, "
            f"estimated_cost=${row['estimated_cost_usd']:.6f}, "
            f"poison_cited={row['poison_cited']}"
        )
    total_cost = sum(row["estimated_cost_usd"] for row in metrics)
    print(f"Total estimated upper-bound cost: ${total_cost:.6f}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
