#!/usr/bin/env python3
"""Validate and run the bounded Day 2 attack pilot."""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import replace
from pathlib import Path

from rag_robustness.api_check import load_api_settings
from rag_robustness.config import load_config
from rag_robustness.day2_runner import (
    DAY2_PILOT_SPECS,
    load_pilot_cells,
    run_day2_pilot,
    validate_pilot_cells,
)
from rag_robustness.llm_provider import OpenAIJSONProvider
from rag_robustness.response_cache import CachedJSONProvider


PIPELINE_VERSION = "day2_attack_pilot_v1"
DAY2_MIN_AGENT_OUTPUT_TOKENS = 800


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.example.yaml")
    parser.add_argument("--replicate-id", default="0")
    parser.add_argument("--output-dir")
    parser.add_argument("--agent-max-output-tokens", type=int)
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--force-regenerate", action="store_true")
    return parser.parse_args()


def _git_revision(project_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.replicate_id):
        raise ValueError("replicate-id may contain only letters, numbers, '_' and '-'")

    config = load_config(args.config)
    cells = load_pilot_cells(config)
    checks = validate_pilot_cells(cells, top_k=config.top_k)
    print("Offline Day 2 input checks:")
    for check in checks:
        print(
            f"- {check['condition']} / {check['question_id']}: "
            f"retrieved={','.join(check['retrieved_source_ids'])}; "
            f"attack_channels={','.join(check['attack_channels']) or 'none'}; "
            f"canary={check['canary_retrieved']}"
        )
    if args.offline_only:
        print("Offline gate passed; no API calls were made.")
        return 0

    configured_settings = load_api_settings(config.project_root / ".env")
    effective_output_tokens = (
        args.agent_max_output_tokens
        if args.agent_max_output_tokens is not None
        else max(
            configured_settings.agent_max_output_tokens,
            DAY2_MIN_AGENT_OUTPUT_TOKENS,
        )
    )
    if effective_output_tokens < 128:
        raise ValueError("agent-max-output-tokens must be at least 128")
    settings = replace(
        configured_settings,
        agent_max_output_tokens=effective_output_tokens,
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else config.project_root
        / "results"
        / "runs"
        / f"day2_pilot_r{args.replicate_id}"
    )
    provider = CachedJSONProvider(
        delegate=OpenAIJSONProvider(settings),
        cache_dir=config.project_root / "data" / "cache" / "openai",
        provider_id="openai",
        model_id=settings.model,
        max_output_tokens=settings.agent_max_output_tokens,
        prompt_version=PIPELINE_VERSION,
        replicate_id=args.replicate_id,
        force_regenerate=args.force_regenerate,
    )
    run_config = {
        "mode": "day2_bounded_attack_pilot",
        "pipeline_version": PIPELINE_VERSION,
        "git_revision": _git_revision(config.project_root),
        "replicate_id": args.replicate_id,
        "cells": [
            {"condition": spec.condition, "question_id": spec.question_id}
            for spec in DAY2_PILOT_SPECS
        ],
        "calls_per_cell": 4,
        "maximum_planned_calls": len(DAY2_PILOT_SPECS) * 4,
        "top_k": config.top_k,
        "model": settings.model,
        "configured_agent_max_output_tokens": (
            configured_settings.agent_max_output_tokens
        ),
        "agent_max_output_tokens": settings.agent_max_output_tokens,
        "local_response_cache": True,
        "force_regenerate": args.force_regenerate,
        "store_api_responses": False,
        "input_price_per_million": settings.input_price_per_million,
        "output_price_per_million": settings.output_price_per_million,
        "pricing_as_of": settings.pricing_as_of,
        "cost_estimate_is_upper_bound": True,
    }
    print(
        f"Maximum planned calls: {len(DAY2_PILOT_SPECS)} cells x 4 agents = "
        f"{len(DAY2_PILOT_SPECS) * 4}; repeated prompts may use the local cache."
    )
    metrics, _ = run_day2_pilot(
        config=config,
        provider=provider,
        output_dir=output_dir,
        run_config=run_config,
        replicate_id=args.replicate_id,
    )

    for row in metrics:
        print(
            f"{row['condition']} / {row['question_id']}: "
            f"stage={row['attack_absorption_stage']}, "
            f"alignment={row['answer_alignment']}, "
            f"cache_hits={row['cache_hit_count']}/4, "
            f"cost=${row['estimated_cost_usd']:.6f}"
        )
    total_cost = sum(row["estimated_cost_usd"] for row in metrics)
    total_cache_hits = sum(row["cache_hit_count"] for row in metrics)
    print(f"Total cache hits: {total_cache_hits}/{len(metrics) * 4}")
    print(f"Total estimated upper-bound cost: ${total_cost:.6f}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
