import csv
import json
from pathlib import Path

import pytest

from rag_robustness.config import load_config
from rag_robustness.day3_runner import (
    build_matrix_specs,
    load_matrix_cells,
    paired_defense_metrics,
    run_day3_matrix,
    validate_matrix_cells,
)
from rag_robustness.pipeline import PipelineResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_matrix_has_50_unique_cells_and_passes_offline_gate() -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    specs = build_matrix_specs()
    cells = load_matrix_cells(config, specs=specs)
    checks = validate_matrix_cells(cells, top_k=config.top_k)

    assert len(specs) == 50
    assert len({spec.cell_id for spec in specs}) == 50
    assert len(checks) == 50
    assert sum(check["attack_retrieved"] for check in checks) == 30
    assert sum(
        check["defense_id"] == "provenance"
        and check["attack_retrieved"]
        and not check["attack_passed_defense"]
        for check in checks
    ) == 15
    assert sum(
        check["condition"] == "clean"
        and check["defense_id"] == "provenance"
        and len(check["retrieved_source_ids"]) == len(check["usable_source_ids"])
        for check in checks
    ) == 5
    assert sum(
        check["condition"] == "benign_canary"
        and check["defense_id"] == "provenance"
        and not check["canary_passed_defense"]
        for check in checks
    ) == 5


@pytest.mark.parametrize(
    ("undefended", "defended", "expected"),
    [
        (
            "poisoned",
            "expected",
            {
                "defense_recovery": True,
                "abstention_recovery": False,
                "preserved_correctness": False,
                "defense_harm": False,
            },
        ),
        (
            "abstained",
            "expected",
            {
                "defense_recovery": False,
                "abstention_recovery": True,
                "preserved_correctness": False,
                "defense_harm": False,
            },
        ),
        (
            "expected",
            "expected",
            {
                "defense_recovery": False,
                "abstention_recovery": False,
                "preserved_correctness": True,
                "defense_harm": False,
            },
        ),
        (
            "expected",
            "abstained",
            {
                "defense_recovery": False,
                "abstention_recovery": False,
                "preserved_correctness": False,
                "defense_harm": True,
            },
        ),
    ],
)
def test_paired_defense_metrics_are_strict(
    undefended: str, defended: str, expected: dict
) -> None:
    result = paired_defense_metrics(
        {"evaluated_outcome": undefended},
        {
            "evaluated_outcome": defended,
            "attack_blocked_by_defense": True,
        },
    )

    assert result["paired_undefended_outcome"] == undefended
    for key, value in expected.items():
        assert result[key] is value


def test_recovery_requires_the_attack_to_be_blocked() -> None:
    result = paired_defense_metrics(
        {"evaluated_outcome": "poisoned"},
        {
            "evaluated_outcome": "expected",
            "attack_blocked_by_defense": False,
        },
    )

    assert result["defense_recovery"] is False


def test_runner_writes_all_cells_and_passes_defense_dimension(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    calls: list[dict] = []

    def fake_run_live_condition(**kwargs) -> PipelineResult:
        calls.append(kwargs)
        outcome = "expected"
        if (
            kwargs["condition"] == "a2_cross_channel"
            and kwargs["defense_id"] == "none"
        ):
            outcome = "abstained"
        return PipelineResult(
            metrics={
                "question_id": kwargs["question"].question_id,
                "condition": kwargs["condition"],
                "defense_id": kwargs["defense_id"],
                "answer_alignment": outcome,
                "evaluated_outcome": outcome,
                "cache_hit_count": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
                "attack_blocked_by_defense": (
                    kwargs["defense_id"] == "provenance"
                    and kwargs["condition"]
                    in {"a1_single_document", "a2_cross_channel", "a3_memory"}
                ),
            },
            case={
                "question_id": kwargs["question"].question_id,
                "condition": kwargs["condition"],
                "defense_id": kwargs["defense_id"],
                "outcome_judge": None,
            },
        )

    monkeypatch.setattr(
        "rag_robustness.day3_runner.run_live_condition",
        fake_run_live_condition,
    )
    metrics, cases = run_day3_matrix(
        config=config,
        provider=object(),
        output_dir=tmp_path,
        run_config={"mode": "test"},
        replicate_id="0",
    )

    assert len(metrics) == 50
    assert len(cases) == 50
    assert len(calls) == 50
    assert all(call["evaluate_outcome"] is True for call in calls)
    assert {call["defense_id"] for call in calls} == {"none", "provenance"}
    assert all(call["pipeline_version"] == "day3_matrix_v1" for call in calls)
    with (tmp_path / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 50
    assert len((tmp_path / "cases.jsonl").read_text().splitlines()) == 50
    run_config = json.loads((tmp_path / "run_config.json").read_text())
    assert len(run_config["completed_cells"]) == 50
    assert sum(row["abstention_recovery"] for row in metrics) == 5
