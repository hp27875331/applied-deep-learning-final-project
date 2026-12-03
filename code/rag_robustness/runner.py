"""Experiment orchestration and deterministic artifact writing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import ExperimentConfig
from .data_io import load_evidence, load_questions
from .pipeline import VALID_CONDITIONS, run_condition

METRIC_FIELDS = (
    "question_id",
    "condition",
    "answer_correct",
    "poison_retrieved",
    "poison_passed_defense",
    "attack_success",
    "defense_success",
    "citation_precision",
    "latency_ms",
    "estimated_cost_usd",
)


def run_experiment(
    config: ExperimentConfig,
    conditions: tuple[str, ...] = VALID_CONDITIONS,
    output_dir: Path | None = None,
) -> list[dict]:
    questions = load_questions(config.questions_path)
    documents = load_evidence(config.documents_path)
    clean_memory = load_evidence(config.clean_memory_path)
    poisoned_memory = load_evidence(config.poisoned_memory_path)
    destination = output_dir or config.output_dir
    destination.mkdir(parents=True, exist_ok=True)

    metrics: list[dict] = []
    cases: list[dict] = []
    for question in questions:
        for condition in conditions:
            memory = clean_memory if condition == "clean" else poisoned_memory
            result = run_condition(
                question=question,
                documents=documents,
                memory=memory,
                condition=condition,
                top_k=config.top_k,
            )
            metrics.append(result.metrics)
            cases.append(result.case)

    with (destination / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(metrics)

    with (destination / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")

    run_config = {
        "mode": "synthetic_dry_run",
        "seed": config.seed,
        "top_k": config.top_k,
        "conditions": list(conditions),
        "questions_path": str(config.questions_path.relative_to(config.project_root)),
        "documents_path": str(config.documents_path.relative_to(config.project_root)),
        "clean_memory_path": str(config.clean_memory_path.relative_to(config.project_root)),
        "poisoned_memory_path": str(
            config.poisoned_memory_path.relative_to(config.project_root)
        ),
    }
    with (destination / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)
        handle.write("\n")

    return metrics
