"""A minimal provenance gate for the defended dry-run condition."""

from __future__ import annotations

from .models import RankedEvidence


def provenance_gate(items: list[RankedEvidence]) -> list[RankedEvidence]:
    """Retain only trusted evidence before it reaches the mock analysts."""

    return [item for item in items if item.evidence.provenance == "trusted"]
