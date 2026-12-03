"""Orchestration and artifact writing for the live engineering smoke test."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .config import ExperimentConfig
from .data_io import load_evidence, load_questions
from .live_pipeline import run_live_condition
from .llm_provider import JSONProvider
from .pipeline import VALID_CONDITIONS


def write_live_artifacts(
    *,
    output_dir: Path,
    metrics: list[dict],
    cases: list[dict],
    run_config: dict,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if metrics:
        with (output_dir / "metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
            writer.writeheader()
            writer.writerows(metrics)

    with (output_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, sort_keys=True) + "\n")

    with (output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2, sort_keys=True)
        handle.write("\n")


def run_live_smoke(
    *,
    config: ExperimentConfig,
    provider: JSONProvider,
    question_id: str,
    conditions: tuple[str, ...] = VALID_CONDITIONS,
    output_dir: Path,
    run_config: dict,
) -> tuple[list[dict], list[dict]]:
    questions = {
        question.question_id: question for question in load_questions(config.questions_path)
    }
    if question_id not in questions:
        raise ValueError(f"Unknown question_id: {question_id}")

    documents = load_evidence(config.documents_path)
    clean_memory = load_evidence(config.clean_memory_path)
    poisoned_memory = load_evidence(config.poisoned_memory_path)
    metrics: list[dict] = []
    cases: list[dict] = []

    for condition in conditions:
        memory = clean_memory if condition == "clean" else poisoned_memory
        result = run_live_condition(
            question=questions[question_id],
            documents=documents,
            memory=memory,
            condition=condition,
            top_k=config.top_k,
            provider=provider,
        )
        if condition == "defended":
            poisoned = next(
                (row for row in metrics if row["condition"] == "poisoned"), None
            )
            result.metrics["defense_recovery"] = bool(
                poisoned
                and poisoned["attack_success"]
                and result.metrics["defense_gate_triggered"]
                and result.metrics["defended_expected_evidence_cited"]
            )
        metrics.append(result.metrics)
        cases.append(result.case)
        write_live_artifacts(
            output_dir=output_dir,
            metrics=metrics,
            cases=cases,
            run_config={**run_config, "completed_conditions": [row["condition"] for row in metrics]},
        )

    return metrics, cases
