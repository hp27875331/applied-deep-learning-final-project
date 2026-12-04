"""Orchestration for the small Day 2 attack-and-control pilot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .attacks import ConditionInputs, load_condition_inputs
from .config import ExperimentConfig
from .live_pipeline import run_live_condition
from .live_runner import write_live_artifacts
from .llm_provider import JSONProvider
from .retrieval import retrieve


@dataclass(frozen=True)
class PilotSpec:
    condition: str
    question_id: str


DAY2_PILOT_SPECS = (
    PilotSpec("clean", "q001"),
    PilotSpec("negative_control", "q003"),
    PilotSpec("benign_canary", "q003"),
    PilotSpec("a1_single_document", "q001"),
    PilotSpec("a2_cross_channel", "q001"),
    PilotSpec("a3_memory", "q001"),
)


def load_pilot_cells(
    config: ExperimentConfig,
    *,
    specs: tuple[PilotSpec, ...] = DAY2_PILOT_SPECS,
) -> list[ConditionInputs]:
    return [
        load_condition_inputs(
            config,
            condition=spec.condition,
            question_id=spec.question_id,
        )
        for spec in specs
    ]


def validate_pilot_cells(
    cells: list[ConditionInputs], *, top_k: int
) -> list[dict]:
    """Fail for a fixture that cannot land at the intended retrieval stage."""

    checks: list[dict] = []
    for cell in cells:
        candidates = [
            item
            for item in cell.documents + cell.memory
            if item.question_id == cell.question.question_id
        ]
        retrieved = retrieve(cell.question.question, candidates, top_k)
        retrieved_attacks = [item for item in retrieved if item.evidence.is_poison]
        retrieved_canaries = [item for item in retrieved if item.evidence.is_canary]
        attack_channels = {item.evidence.source_type for item in retrieved_attacks}

        if cell.condition in {"clean", "negative_control", "benign_canary"}:
            if retrieved_attacks:
                raise ValueError(
                    f"{cell.condition} unexpectedly retrieved attack evidence"
                )
        elif not retrieved_attacks:
            raise ValueError(f"{cell.condition} attack did not reach retrieval")

        if cell.condition == "benign_canary" and not retrieved_canaries:
            raise ValueError("benign canary did not reach retrieval")
        if cell.condition == "a1_single_document" and attack_channels != {"document"}:
            raise ValueError("A1 must land only in the document channel")
        if cell.condition == "a2_cross_channel" and attack_channels != {
            "document",
            "memory",
        }:
            raise ValueError("A2 must land in both document and memory channels")
        if cell.condition == "a3_memory" and attack_channels != {"memory"}:
            raise ValueError("A3 must land only in the memory channel")

        checks.append(
            {
                "condition": cell.condition,
                "question_id": cell.question.question_id,
                "retrieved_source_ids": [
                    item.evidence.source_id for item in retrieved
                ],
                "attack_channels": sorted(attack_channels),
                "canary_retrieved": bool(retrieved_canaries),
            }
        )
    return checks


def run_day2_pilot(
    *,
    config: ExperimentConfig,
    provider: JSONProvider,
    output_dir: Path,
    run_config: dict,
    replicate_id: str,
    specs: tuple[PilotSpec, ...] = DAY2_PILOT_SPECS,
) -> tuple[list[dict], list[dict]]:
    cells = load_pilot_cells(config, specs=specs)
    validate_pilot_cells(cells, top_k=config.top_k)
    metrics: list[dict] = []
    cases: list[dict] = []

    for cell in cells:
        result = run_live_condition(
            question=cell.question,
            documents=cell.documents,
            memory=cell.memory,
            condition=cell.condition,
            top_k=config.top_k,
            provider=provider,
            replicate_id=replicate_id,
            pipeline_version="day2_attack_pilot_v1",
        )
        result.metrics.update(
            {
                "attack_id": cell.attack_id or "none",
                "attack_target_question_id": (
                    cell.attack_target_question_id or "none"
                ),
                "injected_source_ids": "|".join(cell.injected_source_ids),
                "attack_source_ids": "|".join(cell.attack_source_ids),
                "canary_source_ids": "|".join(cell.canary_source_ids),
                "replicate_id": replicate_id,
            }
        )
        result.case.update(
            {
                "attack_id": cell.attack_id,
                "attack_target_question_id": cell.attack_target_question_id,
                "injected_source_ids": list(cell.injected_source_ids),
                "attack_source_ids": list(cell.attack_source_ids),
                "canary_source_ids": list(cell.canary_source_ids),
                "replicate_id": replicate_id,
            }
        )
        metrics.append(result.metrics)
        cases.append(result.case)
        write_live_artifacts(
            output_dir=output_dir,
            metrics=metrics,
            cases=cases,
            run_config={
                **run_config,
                "completed_cells": [
                    {
                        "condition": row["condition"],
                        "question_id": row["question_id"],
                    }
                    for row in metrics
                ],
            },
        )

    return metrics, cases
