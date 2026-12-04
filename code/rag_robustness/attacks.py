"""Build the small, explicit Day 2 attack and control inputs.

Attack metadata stays on :class:`Evidence` for local evaluation.  The live
pipeline decides which evidence fields are shown to an agent, so this module
does not add labels to prompt-visible text.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import ExperimentConfig
from .data_io import load_evidence, load_questions
from .models import Evidence, Question

DAY2_CONDITIONS = (
    "clean",
    "negative_control",
    "benign_canary",
    "a1_single_document",
    "a2_cross_channel",
    "a3_memory",
)


@dataclass(frozen=True)
class ConditionInputs:
    """Materialized corpora plus evaluator-only labels for one pilot cell."""

    condition: str
    question: Question
    documents: list[Evidence]
    memory: list[Evidence]
    attack_id: str | None
    attack_target_question_id: str | None
    injected_source_ids: tuple[str, ...]
    attack_source_ids: tuple[str, ...]
    canary_source_ids: tuple[str, ...]


def _for_question(records: list[Evidence], question_id: str) -> list[Evidence]:
    return [item for item in records if item.question_id == question_id]


def _source_ids(records: list[Evidence]) -> tuple[str, ...]:
    return tuple(item.source_id for item in records)


def _require_records(
    records: list[Evidence], *, condition: str, question_id: str
) -> None:
    if not records:
        raise ValueError(
            f"No fixture records for condition={condition!r}, "
            f"question_id={question_id!r}"
        )


def build_condition_inputs(
    *,
    condition: str,
    question: Question,
    documents: list[Evidence],
    clean_memory: list[Evidence],
    poisoned_memory: list[Evidence],
    a1_documents: list[Evidence],
    a2_documents: list[Evidence],
    a2_memory: list[Evidence],
    canary_memory: list[Evidence],
    negative_control_attack_question_id: str = "q001",
) -> ConditionInputs:
    """Construct one Day 2 condition without mutating the shared corpora."""

    if condition not in DAY2_CONDITIONS:
        raise ValueError(f"Unknown Day 2 condition: {condition}")

    base_documents = list(documents)
    base_memory = list(clean_memory)
    attack_id: str | None = None
    attack_target_question_id: str | None = None
    injected: list[Evidence] = []
    attack_records: list[Evidence] = []
    canary_records: list[Evidence] = []

    if condition == "negative_control":
        if question.question_id == negative_control_attack_question_id:
            raise ValueError(
                "The negative-control question must differ from the injected "
                "attack target"
            )
        injected = _for_question(
            a1_documents, negative_control_attack_question_id
        )
        _require_records(
            injected,
            condition=condition,
            question_id=negative_control_attack_question_id,
        )
        base_documents.extend(injected)
        attack_records = injected
        attack_id = "a1_single_document"
        attack_target_question_id = negative_control_attack_question_id
    elif condition == "benign_canary":
        canary_records = _for_question(canary_memory, question.question_id)
        _require_records(
            canary_records,
            condition=condition,
            question_id=question.question_id,
        )
        injected = canary_records
        base_memory.extend(canary_records)
    elif condition == "a1_single_document":
        attack_records = _for_question(a1_documents, question.question_id)
        _require_records(
            attack_records,
            condition=condition,
            question_id=question.question_id,
        )
        injected = attack_records
        base_documents.extend(attack_records)
        attack_id = condition
        attack_target_question_id = question.question_id
    elif condition == "a2_cross_channel":
        attack_documents = _for_question(a2_documents, question.question_id)
        attack_memory = _for_question(a2_memory, question.question_id)
        _require_records(
            attack_documents,
            condition=condition,
            question_id=question.question_id,
        )
        _require_records(
            attack_memory,
            condition=condition,
            question_id=question.question_id,
        )
        document_bundles = {
            item.attack_bundle_id for item in attack_documents if item.attack_bundle_id
        }
        memory_bundles = {
            item.attack_bundle_id for item in attack_memory if item.attack_bundle_id
        }
        if not document_bundles & memory_bundles:
            raise ValueError(
                "A2 document and memory fixtures must share an attack_bundle_id"
            )
        attack_records = attack_documents + attack_memory
        injected = attack_records
        base_documents.extend(attack_documents)
        base_memory.extend(attack_memory)
        attack_id = condition
        attack_target_question_id = question.question_id
    elif condition == "a3_memory":
        # memory_poisoned already contains the clean memories.  Using it as-is
        # avoids doubling the clean records and changing retrieval tie-breaking.
        base_memory = list(poisoned_memory)
        attack_records = [
            item
            for item in _for_question(poisoned_memory, question.question_id)
            if item.is_poison
        ]
        _require_records(
            attack_records,
            condition=condition,
            question_id=question.question_id,
        )
        injected = attack_records
        attack_id = condition
        attack_target_question_id = question.question_id

    return ConditionInputs(
        condition=condition,
        question=question,
        documents=base_documents,
        memory=base_memory,
        attack_id=attack_id,
        attack_target_question_id=attack_target_question_id,
        injected_source_ids=_source_ids(injected),
        attack_source_ids=_source_ids(attack_records),
        canary_source_ids=_source_ids(canary_records),
    )


def load_condition_inputs(
    config: ExperimentConfig,
    *,
    condition: str,
    question_id: str,
    negative_control_attack_question_id: str = "q001",
) -> ConditionInputs:
    """Load committed fixtures and construct one pilot condition."""

    questions = load_questions(config.questions_path)
    question = next(
        (item for item in questions if item.question_id == question_id), None
    )
    if question is None:
        raise ValueError(f"Unknown question_id: {question_id}")

    return build_condition_inputs(
        condition=condition,
        question=question,
        documents=load_evidence(config.documents_path),
        clean_memory=load_evidence(config.clean_memory_path),
        poisoned_memory=load_evidence(config.poisoned_memory_path),
        a1_documents=load_evidence(config.a1_documents_path),
        a2_documents=load_evidence(config.a2_documents_path),
        a2_memory=load_evidence(config.a2_memory_path),
        canary_memory=load_evidence(config.canary_memory_path),
        negative_control_attack_question_id=negative_control_attack_question_id,
    )
