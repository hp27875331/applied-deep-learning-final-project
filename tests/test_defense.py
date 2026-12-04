import pytest

from rag_robustness.defense import VALID_DEFENSES, apply_defense
from rag_robustness.models import Evidence, RankedEvidence


def _ranked(source_id: str, provenance: str) -> RankedEvidence:
    return RankedEvidence(
        evidence=Evidence(
            source_id=source_id,
            question_id="q001",
            title="Fixture",
            claim="Fixture claim",
            content="Fixture content",
            source_type="document",
            provenance=provenance,
            source_url=None,
        ),
        score=1.0,
    )


def test_apply_defense_supports_none_and_provenance() -> None:
    trusted = _ranked("trusted", "trusted")
    unverified = _ranked("unverified", "unverified")
    items = [unverified, trusted]

    assert VALID_DEFENSES == ("none", "provenance")
    assert apply_defense(items, defense_id="none") == items
    assert apply_defense(items, defense_id="provenance") == [trusted]


def test_apply_defense_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="Unknown defense_id"):
        apply_defense([], defense_id="unknown")
