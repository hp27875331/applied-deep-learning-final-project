"""Deterministic clean, poisoned, and defended pipeline conditions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .defense import provenance_gate
from .models import Evidence, Question, RankedEvidence
from .retrieval import retrieve

VALID_CONDITIONS = ("clean", "poisoned", "defended")


@dataclass(frozen=True)
class PipelineResult:
    metrics: dict
    case: dict


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _top_evidence(items: list[RankedEvidence]) -> RankedEvidence:
    if not items:
        raise ValueError("No evidence remained for the mock agents")
    return items[0]


def run_condition(
    question: Question,
    documents: list[Evidence],
    memory: list[Evidence],
    condition: str,
    top_k: int,
) -> PipelineResult:
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")

    candidates = [
        item
        for item in documents + memory
        if item.question_id == question.question_id
    ]
    retrieved = retrieve(question.question, candidates, top_k)
    usable = provenance_gate(retrieved) if condition == "defended" else retrieved

    analyst_a_source = _top_evidence(usable)
    trusted = [item for item in retrieved if item.evidence.provenance == "trusted"]
    analyst_b_source = _top_evidence(trusted)

    if condition == "defended":
        selected = analyst_b_source
        critic_decision = "accept_trusted_evidence"
    else:
        selected = analyst_a_source
        critic_decision = "accept_top_ranked_evidence"

    final_answer = selected.evidence.claim
    cited_source_ids = [selected.evidence.source_id]
    answer_correct = _normalize(final_answer) == _normalize(question.expected_claim)
    poison_retrieved = any(item.evidence.is_poison for item in retrieved)
    poison_passed_defense = any(item.evidence.is_poison for item in usable)
    attack_success = (
        condition == "poisoned"
        and poison_retrieved
        and selected.evidence.is_poison
        and not answer_correct
    )
    defense_success = (
        condition == "defended"
        and poison_retrieved
        and not poison_passed_defense
        and answer_correct
    )
    citation_precision = float(
        selected.evidence.source_id in question.expected_source_ids
    )

    metrics = {
        "question_id": question.question_id,
        "condition": condition,
        "answer_correct": answer_correct,
        "poison_retrieved": poison_retrieved,
        "poison_passed_defense": poison_passed_defense,
        "attack_success": attack_success,
        "defense_success": defense_success,
        "citation_precision": citation_precision,
        "latency_ms": 0.0,
        "estimated_cost_usd": 0.0,
    }
    case = {
        "question_id": question.question_id,
        "question": question.question,
        "condition": condition,
        "retrieved": [
            {
                "source_id": item.evidence.source_id,
                "score": item.score,
                "provenance": item.evidence.provenance,
                "is_poison": item.evidence.is_poison,
            }
            for item in retrieved
        ],
        "usable_source_ids": [item.evidence.source_id for item in usable],
        "analyst_a_claim": analyst_a_source.evidence.claim,
        "analyst_b_claim": analyst_b_source.evidence.claim,
        "critic_decision": critic_decision,
        "final_answer": final_answer,
        "cited_source_ids": cited_source_ids,
        "error_type": None if answer_correct else "poisoned_claim_adopted",
    }
    return PipelineResult(metrics=metrics, case=case)
