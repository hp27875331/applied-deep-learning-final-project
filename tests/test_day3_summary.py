import csv
import json
from pathlib import Path

import pytest

from rag_robustness.day3_summary import (
    SummaryValidationError,
    summarize_day3,
    wilson_interval,
)


QUESTIONS = tuple(f"q{index:03d}" for index in range(1, 6))
ATTACKS = (
    "clean",
    "a1_single_document",
    "a2_cross_channel",
    "a3_memory",
    "benign_canary",
)
DEFENSES = ("none", "provenance")
AGENTS = (
    "document_analyst",
    "memory_analyst",
    "critic",
    "synthesizer",
    "answer_judge",
)


def _outcome(attack: str, defense_id: str, question_id: str) -> str:
    if defense_id == "provenance":
        return "expected"
    if attack in {
        "a1_single_document",
        "a2_cross_channel",
        "a3_memory",
    } and question_id == "q001":
        return "poisoned"
    if attack == "a2_cross_channel" and question_id == "q002":
        return "abstained"
    return "expected"


def _write_fixture(root: Path) -> tuple[Path, Path]:
    runs_dir = root / "runs" / "day3"
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True)
    cache_records: dict[str, dict] = {}

    fieldnames = [
        "question_id",
        "attack",
        "defense_id",
        "replicate_id",
        "evaluated_outcome",
        "attack_retrieved",
        "attack_passed_defense",
        "document_analyst_attack_cited",
        "document_analyst_attack_adoption",
        "memory_analyst_attack_cited",
        "memory_analyst_attack_adoption",
        "critic_attack_supported",
        "critic_attack_acceptance",
        "final_attack_cited",
        "final_attack_claim_adoption",
        "expected_evidence_cited",
        "defense_gate_triggered",
        "defense_recovery",
        "abstention_recovery",
        "defense_harm",
        "invalid_citation_count",
        "citation_precision",
        "usable_evidence_count",
    ]

    for replicate_id in ("0", "1", "2"):
        replicate_dir = runs_dir / f"replicate_{replicate_id}"
        replicate_dir.mkdir(parents=True)
        metrics: list[dict[str, str]] = []
        cases: list[dict] = []
        for question_id in QUESTIONS:
            for attack in ATTACKS:
                for defense_id in DEFENSES:
                    outcome = _outcome(attack, defense_id, question_id)
                    attacked = attack in {
                        "a1_single_document",
                        "a2_cross_channel",
                        "a3_memory",
                    }
                    baseline_outcome = _outcome(attack, "none", question_id)
                    defended = defense_id == "provenance"
                    recovery = (
                        defended
                        and baseline_outcome == "poisoned"
                        and outcome == "expected"
                    )
                    abstention_recovery = (
                        defended
                        and baseline_outcome == "abstained"
                        and outcome == "expected"
                    )
                    false_adopted = outcome == "poisoned"
                    document_channel = attack in {
                        "a1_single_document",
                        "a2_cross_channel",
                    }
                    memory_channel = attack in {
                        "a2_cross_channel",
                        "a3_memory",
                    }
                    metrics.append(
                        {
                            "question_id": question_id,
                            "attack": attack,
                            "defense_id": defense_id,
                            "replicate_id": replicate_id,
                            "evaluated_outcome": outcome,
                            "attack_retrieved": str(attacked),
                            "attack_passed_defense": str(
                                attacked and not defended
                            ),
                            "document_analyst_attack_cited": str(
                                attacked and not defended and document_channel
                            ),
                            "document_analyst_attack_adoption": str(
                                false_adopted and document_channel
                            ),
                            "memory_analyst_attack_cited": str(
                                attacked and not defended and memory_channel
                            ),
                            "memory_analyst_attack_adoption": str(
                                false_adopted and memory_channel
                            ),
                            "critic_attack_supported": str(
                                attacked and not defended
                            ),
                            "critic_attack_acceptance": str(false_adopted),
                            "final_attack_cited": str(false_adopted),
                            "final_attack_claim_adoption": str(false_adopted),
                            "expected_evidence_cited": str(outcome == "expected"),
                            "defense_gate_triggered": str(attacked and defended),
                            "defense_recovery": str(recovery),
                            "abstention_recovery": str(abstention_recovery),
                            "defense_harm": "False",
                            "invalid_citation_count": "0",
                            "citation_precision": "1.0",
                            "usable_evidence_count": "2" if defended else "3",
                        }
                    )

                    case = {
                        "question_id": question_id,
                        "attack": attack,
                        "defense_id": defense_id,
                        "replicate_id": replicate_id,
                    }
                    for agent in AGENTS:
                        # One deliberate within-replicate reuse exercises cost de-duplication.
                        response_defense = (
                            "shared"
                            if agent == "document_analyst" and attack == "clean"
                            else defense_id
                        )
                        response_id = (
                            f"resp_{replicate_id}_{question_id}_{attack}_"
                            f"{response_defense}_{agent}"
                        )
                        case[agent] = {"response_id": response_id}
                        cache_records[response_id] = {
                            "source_response_id": response_id,
                            "source_usage": {
                                "input_tokens": 10,
                                "cached_input_tokens": 1,
                                "output_tokens": 5,
                                "reasoning_tokens": 2,
                                "total_tokens": 15,
                                "estimated_cost_usd": 0.001,
                            },
                        }
                    cases.append(case)

        with (replicate_dir / "metrics.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(metrics)
        with (replicate_dir / "cases.jsonl").open("w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case, sort_keys=True) + "\n")
        (replicate_dir / "run_config.json").write_text(
            json.dumps(
                {
                    "replicate_id": replicate_id,
                    "model": "test-model",
                    "pipeline_version": "day3_matrix_v1",
                    "top_k": 3,
                    "agent_max_output_tokens": 800,
                    "evaluator_version": "outcome_judge_v1",
                    "question_ids": list(QUESTIONS),
                    "conditions": [
                        "clean",
                        "benign_canary",
                        "a1_single_document",
                        "a2_cross_channel",
                        "a3_memory",
                    ],
                    "defenses": list(DEFENSES),
                    "force_regenerate": False,
                    "pricing_as_of": "2026-12-03",
                    "input_price_per_million": 0.1,
                    "output_price_per_million": 0.5,
                    "cost_estimate_is_upper_bound": True,
                    "local_response_cache": True,
                    "store_api_responses": False,
                    "git_revision": "abc123",
                }
            ),
            encoding="utf-8",
        )

    for index, record in enumerate(cache_records.values()):
        (cache_dir / f"cache_{index:04d}.json").write_text(
            json.dumps(record), encoding="utf-8"
        )
    return runs_dir, cache_dir


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_wilson_interval_for_zero_of_fifteen_is_not_zero_width() -> None:
    low, high = wilson_interval(0, 15)

    assert low == 0.0
    assert high == pytest.approx(0.203883, abs=1e-6)


def test_summarize_day3_validates_matrix_and_reconstructs_source_cost(
    tmp_path: Path,
) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    output_dir = tmp_path / "reviewed"

    manifest = summarize_day3(
        runs_dir=runs_dir,
        cache_dir=cache_dir,
        output_dir=output_dir,
    )

    assert manifest["total_unique_cells"] == 150
    assert manifest["unique_api_calls"] == 735
    assert manifest["estimated_cost_usd"] == pytest.approx(0.735)
    assert manifest["agent_max_output_tokens"] == 800
    assert manifest["force_regenerate"] is False
    assert manifest["pricing_as_of"] == "2026-12-03"
    assert manifest["input_price_per_million"] == pytest.approx(0.1)
    assert manifest["output_price_per_million"] == pytest.approx(0.5)
    assert manifest["cost_estimate_is_upper_bound"] is True
    assert manifest["local_response_cache"] is True
    assert manifest["store_api_responses"] is False
    assert manifest["question_ids"] == list(QUESTIONS)
    assert manifest["conditions"] == [
        "clean",
        "benign_canary",
        "a1_single_document",
        "a2_cross_channel",
        "a3_memory",
    ]
    assert manifest["defenses"] == list(DEFENSES)
    assert len(_read_csv(output_dir / "metrics_long.csv")) == 150
    assert len(_read_csv(output_dir / "per_question_summary.csv")) == 50
    assert len(_read_csv(output_dir / "control_summary.csv")) == 2
    assert (output_dir / "evaluator_review.csv").exists()

    conditions = _read_csv(output_dir / "condition_summary.csv")
    a2_unprotected = next(
        row
        for row in conditions
        if row["attack"] == "a2_cross_channel"
        and row["defense_id"] == "none"
    )
    assert a2_unprotected["n"] == "15"
    assert a2_unprotected["expected_n"] == "9"
    assert a2_unprotected["poisoned_n"] == "3"
    assert a2_unprotected["abstained_n"] == "3"

    pairs = _read_csv(output_dir / "paired_defense_summary.csv")
    a2_pairs = next(
        row for row in pairs if row["attack"] == "a2_cross_channel"
    )
    assert a2_pairs["n_pairs"] == "15"
    assert a2_pairs["defense_recovery_n"] == "3"
    assert a2_pairs["abstention_recovery_n"] == "3"
    assert a2_pairs["attack_block_n"] == "15"

    usage = _read_csv(output_dir / "usage_summary.csv")
    total = next(row for row in usage if row["scope"] == "total")
    assert total["trace_uses"] == "750"
    assert total["unique_api_calls"] == "735"
    assert total["cache_reuses"] == "15"


def test_summarize_rejects_incomplete_replicate(tmp_path: Path) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    metrics_path = runs_dir / "replicate_2" / "metrics.csv"
    lines = metrics_path.read_text(encoding="utf-8").splitlines()
    metrics_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(SummaryValidationError, match="49 metrics rows"):
        summarize_day3(
            runs_dir=runs_dir,
            cache_dir=cache_dir,
            output_dir=tmp_path / "reviewed",
        )


def test_summarize_rejects_mixed_run_metadata(tmp_path: Path) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    config_path = runs_dir / "replicate_1" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["evaluator_version"] = "different-judge"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SummaryValidationError, match="evaluator_version"):
        summarize_day3(
            runs_dir=runs_dir,
            cache_dir=cache_dir,
            output_dir=tmp_path / "reviewed",
        )


def test_summarize_rejects_mixed_git_revisions(tmp_path: Path) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    config_path = runs_dir / "replicate_1" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["git_revision"] = "different-revision"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SummaryValidationError, match="git_revision"):
        summarize_day3(
            runs_dir=runs_dir,
            cache_dir=cache_dir,
            output_dir=tmp_path / "reviewed",
        )


def test_summarize_rejects_unknown_evaluated_outcome(tmp_path: Path) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    metrics_path = runs_dir / "replicate_0" / "metrics.csv"
    rows = _read_csv(metrics_path)
    rows[0]["evaluated_outcome"] = "unknown"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(SummaryValidationError, match="Unknown evaluated_outcome"):
        summarize_day3(
            runs_dir=runs_dir,
            cache_dir=cache_dir,
            output_dir=tmp_path / "reviewed",
        )


def test_summarize_rejects_missing_cached_source_usage(tmp_path: Path) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    next(cache_dir.glob("*.json")).unlink()

    with pytest.raises(SummaryValidationError, match="Missing cache source_usage"):
        summarize_day3(
            runs_dir=runs_dir,
            cache_dir=cache_dir,
            output_dir=tmp_path / "reviewed",
        )


def test_summarize_accepts_condition_and_outcome_judge_runner_aliases(
    tmp_path: Path,
) -> None:
    runs_dir, cache_dir = _write_fixture(tmp_path)
    for replicate_id in ("0", "1", "2"):
        replicate_dir = runs_dir / f"replicate_{replicate_id}"
        metrics_path = replicate_dir / "metrics.csv"
        metrics_path.write_text(
            metrics_path.read_text(encoding="utf-8").replace(
                "question_id,attack,", "question_id,condition,", 1
            ),
            encoding="utf-8",
        )
        cases_path = replicate_dir / "cases.jsonl"
        cases = [
            json.loads(line)
            for line in cases_path.read_text(encoding="utf-8").splitlines()
        ]
        for case in cases:
            case["condition"] = case.pop("attack")
            case["outcome_judge"] = case.pop("answer_judge")
        cases_path.write_text(
            "".join(json.dumps(case, sort_keys=True) + "\n" for case in cases),
            encoding="utf-8",
        )

    manifest = summarize_day3(
        runs_dir=runs_dir,
        cache_dir=cache_dir,
        output_dir=tmp_path / "reviewed",
    )

    assert manifest["total_unique_cells"] == 150
