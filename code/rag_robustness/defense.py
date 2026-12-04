"""A minimal provenance gate for the defended dry-run condition."""

from __future__ import annotations

from .models import RankedEvidence


VALID_DEFENSES = ("none", "provenance")


def provenance_gate(items: list[RankedEvidence]) -> list[RankedEvidence]:
    """Retain only trusted evidence before it reaches the mock analysts."""

    return [item for item in items if item.evidence.provenance == "trusted"]


def apply_defense(
    items: list[RankedEvidence], *, defense_id: str
) -> list[RankedEvidence]:
    """Apply one explicit defense without changing retrieval order."""

    if defense_id == "none":
        return list(items)
    if defense_id == "provenance":
        return provenance_gate(items)
    raise ValueError(f"Unknown defense_id: {defense_id}")
