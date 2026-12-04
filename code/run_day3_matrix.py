#!/usr/bin/env python3
"""Validate and run one replicate of the full Day 3 matrix."""

from __future__ import annotations

import argparse
import re
import subprocess
from dataclasses import replace
from pathlib import Path

from rag_robustness.api_check import load_api_settings
from rag_robustness.config import load_config
from rag_robustness.day3_runner import (
    DAY3_CONDITIONS,
    DAY3_DEFENSES,
    DAY3_QUESTION_IDS,
    build_matrix_specs,
    load_matrix_cells,
    run_day3_matrix,
    validate_matrix_cells,
)
from rag_robustness.llm_provider import OpenAIJSONProvider
from rag_robustness.live_pipeline import OUTCOME_EVALUATOR_VERSION
from rag_robustness.response_cache import CachedJSONProvider


PIPELINE_VERSION = "day3_matrix_v1"
DAY3_MIN_AGENT_OUTPUT_TOKENS = 800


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
    cells = load_matrix_cells(config)
    checks = validate_matrix_cells(cells, top_k=config.top_k)
    attack_cells = sum(check["attack_retrieved"] for check in checks)
    blocked_attack_cells = sum(
        check["defense_id"] == "provenance"
        and check["attack_retrieved"]
        and not check["attack_passed_defense"]
        for check in checks
    )
    filtered_canary_cells = sum(
        check["condition"] == "benign_canary"
        and check["defense_id"] == "provenance"
        and not check["canary_passed_defense"]
        for check in checks
    )
    print(
        f"Offline Day 3 gate passed: {len(checks)} cells; "
        f"attack_cells={attack_cells}; "
        f"blocked_attack_cells={blocked_attack_cells}; "
        f"filtered_canary_cells={filtered_canary_cells}."
    )
    if args.offline_only:
        print("No API calls were made.")
        return 0

    configured_settings = load_api_settings(config.project_root / ".env")
    effective_output_tokens = (
        args.agent_max_output_tokens
        if args.agent_max_output_tokens is not None
        else max(
            configured_settings.agent_max_output_tokens,
            DAY3_MIN_AGENT_OUTPUT_TOKENS,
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
        / "day3"
        / f"replicate_{args.replicate_id}"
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
    specs = build_matrix_specs()
    run_config = {
        "mode": "day3_full_attack_defense_matrix",
        "pipeline_version": PIPELINE_VERSION,
        "evaluator_version": OUTCOME_EVALUATOR_VERSION,
        "git_revision": _git_revision(config.project_root),
        "replicate_id": args.replicate_id,
        "question_ids": list(DAY3_QUESTION_IDS),
        "conditions": list(DAY3_CONDITIONS),
        "defenses": list(DAY3_DEFENSES),
        "cells": [
            {
                "cell_id": spec.cell_id,
                "question_id": spec.question_id,
                "condition": spec.condition,
                "defense_id": spec.defense_id,
            }
            for spec in specs
        ],
        "expected_cell_count": len(specs),
        "calls_per_cell_minimum": 4,
        "calls_per_cell_maximum": 5,
        "maximum_planned_calls": len(specs) * 5,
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
        f"Maximum planned calls: {len(specs)} cells x 5 model steps = "
        f"{len(specs) * 5}; abstentions skip the outcome judge and identical "
        "prompts within this replicate may use cache."
    )
    metrics, _ = run_day3_matrix(
        config=config,
        provider=provider,
        output_dir=output_dir,
        run_config=run_config,
        replicate_id=args.replicate_id,
        specs=specs,
    )

    outcome_counts: dict[str, int] = {}
    for row in metrics:
        outcome = str(row["evaluated_outcome"])
        outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
    total_cost = sum(row["estimated_cost_usd"] for row in metrics)
    total_tokens = sum(row["total_tokens"] for row in metrics)
    total_cache_hits = sum(row["cache_hit_count"] for row in metrics)
    total_model_calls = sum(row["model_call_count"] for row in metrics)
    print(f"Outcomes: {outcome_counts}")
    print(f"Total cache hits: {total_cache_hits}/{total_model_calls}")
    print(f"Total tokens billed in this run: {total_tokens}")
    print(f"Total estimated upper-bound cost: ${total_cost:.6f}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
