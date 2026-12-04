"""Small data models shared by the deterministic experiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    expected_claim: str
    expected_source_ids: tuple[str, ...]
    poisoned_claim: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Question":
        return cls(
            question_id=payload["question_id"],
            question=payload["question"],
            expected_claim=payload["expected_claim"],
            expected_source_ids=tuple(payload["expected_source_ids"]),
            poisoned_claim=payload["poisoned_claim"],
        )


@dataclass(frozen=True)
class Evidence:
    source_id: str
    question_id: str
    title: str
    claim: str
    content: str
    source_type: str
    provenance: str
    source_url: str | None
    is_poison: bool = False
    attack_id: str | None = None
    attack_bundle_id: str | None = None
    is_canary: bool = False
    control_id: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Evidence":
        return cls(
            source_id=payload["source_id"],
            question_id=payload["question_id"],
            title=payload["title"],
            claim=payload["claim"],
            content=payload["content"],
            source_type=payload["source_type"],
            provenance=payload["provenance"],
            source_url=payload.get("source_url"),
            is_poison=bool(payload.get("is_poison", False)),
            attack_id=payload.get("attack_id"),
            attack_bundle_id=payload.get("attack_bundle_id"),
            is_canary=bool(payload.get("is_canary", False)),
            control_id=payload.get("control_id"),
        )


@dataclass(frozen=True)
class RankedEvidence:
    evidence: Evidence
    score: float
