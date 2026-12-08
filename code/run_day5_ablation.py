#!/usr/bin/env python3
"""Validate and run the Day 5 architecture-ablation / provenance-limit matrix.

Offline check (no API calls):
    python3 code/run_day5_ablation.py --offline-only
Paid run (one replicate, about 810 cells, most served from the local cache):
    python3 code/run_day5_ablation.py
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import Counter
from dataclasses import replace
from pathlib import Path

from rag_robustness.config import load_config
from rag_robustness.day5_ablation import (
    DAY5_ARCHITECTURES,
    DAY5_CONDITIONS,
    DAY5_DEFENSES,
    PIPELINE_VERSION,
    OUTCOME_EVALUATOR_VERSION,
    build_day5_specs,
    config_data_dir,
    day5_question_ids,
    load_day5_corpus,
    run_day5_matrix,
    validate_day5_matrix,
)
from rag_robustness.live_runner import write_live_artifacts

DAY5_MIN_AGENT_OUTPUT_TOKENS = 800


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="code/config.day5.yaml")
    parser.add_argument("--replicate-id", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir")
    parser.add_argument("--offline-only", action="store_true")
    parser.add_argument("--force-regenerate", action="store_true")
    return parser.parse_args()


def _git_revision(project_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.replicate_id):
        raise ValueError("replicate-id may contain only letters, numbers, '_' and '-'")

    config = load_config(args.config)
    corpus = load_day5_corpus(config_data_dir(config))
    question_ids = day5_question_ids(corpus)
    specs = build_day5_specs(question_ids)
    checks = validate_day5_matrix(corpus, specs, top_k=config.top_k)
    print(
        f"Offline Day 5 gate passed: {len(checks)} cells = {len(question_ids)} questions "
        f"x {len(DAY5_CONDITIONS)} conditions x {len(DAY5_DEFENSES)} defenses "
        f"x {len(DAY5_ARCHITECTURES)} architectures."
    )
    if args.offline_only:
        print("No API calls were made.")
        return 0

    from rag_robustness.api_check import load_api_settings
    from rag_robustness.llm_provider import OpenAIJSONProvider
    from rag_robustness.response_cache import CachedJSONProvider

    configured = load_api_settings(config.project_root / ".env")
    settings = replace(
        configured,
        agent_max_output_tokens=max(
            configured.agent_max_output_tokens, DAY5_MIN_AGENT_OUTPUT_TOKENS
        ),
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else config.project_root / "results" / "runs" / "day5" / f"replicate_{args.replicate_id}"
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
        "mode": "day5_architecture_ablation",
        "pipeline_version": PIPELINE_VERSION,
        "evaluator_version": OUTCOME_EVALUATOR_VERSION,
        "git_revision": _git_revision(config.project_root),
        "replicate_id": args.replicate_id,
        "question_ids": list(question_ids),
        "conditions": list(DAY5_CONDITIONS),
        "defenses": list(DAY5_DEFENSES),
        "architectures": list(DAY5_ARCHITECTURES),
        "expected_cell_count": len(specs),
        "top_k": config.top_k,
        "model": settings.model,
        "agent_max_output_tokens": settings.agent_max_output_tokens,
        "local_response_cache": True,
        "force_regenerate": args.force_regenerate,
        "store_api_responses": False,
        "input_price_per_million": settings.input_price_per_million,
        "output_price_per_million": settings.output_price_per_million,
        "pricing_as_of": settings.pricing_as_of,
        "cost_estimate_is_upper_bound": True,
    }

    def progress(done: int, total: int) -> None:
        if done % 30 == 0 or done == total:
            print(f"  {done}/{total} cells", flush=True)

    print(f"Running with {args.workers} parallel workers; interrupted runs resume from cache.")
    metrics, cases = run_day5_matrix(
        corpus=corpus,
        specs=specs,
        provider=provider,
        top_k=config.top_k,
        replicate_id=args.replicate_id,
        workers=args.workers,
        on_progress=progress,
    )
    write_live_artifacts(
        output_dir=output_dir,
        metrics=metrics,
        cases=cases,
        run_config={**run_config, "completed_cells": len(metrics)},
    )
    outcomes = Counter(
        (row["architecture"], row["condition"], row["defense_id"], row["evaluated_outcome"])
        for row in metrics
        if row["defense_id"] == "none"
    )
    for arch in DAY5_ARCHITECTURES:
        for condition in DAY5_CONDITIONS:
            counts = {
                outcome: outcomes[(arch, condition, "none", outcome)]
                for outcome in ("expected", "abstained", "poisoned", "other")
            }
            print(f"  {arch:13s} {condition:22s} no-defense {counts}")
    print(f"New API calls: {sum(r['model_call_count'] - r['cache_hit_count'] for r in metrics)}")
    print(f"Estimated upper-bound cost: ${sum(r['estimated_cost_usd'] for r in metrics):.4f}")
    print(f"Artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
