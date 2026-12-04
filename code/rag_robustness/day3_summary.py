"""Validate and summarize the fixed Day 3 experiment matrix."""

from __future__ import annotations

import csv
import io
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPLICATE_IDS = ("0", "1", "2")
EXPECTED_QUESTION_IDS = tuple(f"q{index:03d}" for index in range(1, 6))
EXPECTED_CONDITIONS = (
    "clean",
    "benign_canary",
    "a1_single_document",
    "a2_cross_channel",
    "a3_memory",
)
ROWS_PER_REPLICATE = 50
EXPECTED_TOTAL_ROWS = len(REPLICATE_IDS) * ROWS_PER_REPLICATE
DEFENSE_IDS = ("none", "provenance")
ALLOWED_OUTCOMES = ("expected", "poisoned", "abstained", "other")
TRACE_KEYS = (
    "document_analyst",
    "memory_analyst",
    "critic",
    "synthesizer",
)
USAGE_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "estimated_cost_usd",
)
EVALUATOR_REVIEW_FIELDS = (
    "replicate_id",
    "question_id",
    "attack",
    "defense_id",
    "lexical_proxy",
    "evaluated_outcome",
    "final_answer",
    "evaluator_rationale",
)
REQUIRED_METRIC_FIELDS = {
    "question_id",
    "defense_id",
    "replicate_id",
    "evaluated_outcome",
}
CONSISTENT_CONFIG_FIELDS = (
    "model",
    "pipeline_version",
    "top_k",
    "agent_max_output_tokens",
    "evaluator_version",
    "pricing_as_of",
    "input_price_per_million",
    "output_price_per_million",
    "cost_estimate_is_upper_bound",
    "git_revision",
    "local_response_cache",
    "store_api_responses",
)


class SummaryValidationError(ValueError):
    """Raised when raw Day 3 artifacts do not form the fixed matrix."""


@dataclass(frozen=True)
class LoadedArtifacts:
    metrics: list[dict[str, str]]
    cases_by_key: dict[tuple[str, str, str, str], dict[str, Any]]
    run_configs: list[dict[str, Any]]
    metric_fieldnames: list[str]


def _normal(value: Any) -> str:
    return str(value).strip()


def _attack_value(row: dict[str, Any]) -> str:
    value = row.get("attack") or row.get("condition")
    if value is None or not _normal(value):
        raise SummaryValidationError("Missing cell identity field: attack/condition")
    return _normal(value)


def _cell_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    try:
        return (
            _normal(row["replicate_id"]),
            _normal(row["question_id"]),
            _attack_value(row),
            _normal(row["defense_id"]),
        )
    except KeyError as exc:
        raise SummaryValidationError(
            f"Missing cell identity field: {exc.args[0]}"
        ) from exc


def _read_metrics(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError as exc:
        raise SummaryValidationError(f"Cannot read {path}") from exc
    missing = REQUIRED_METRIC_FIELDS - set(fieldnames)
    if missing:
        raise SummaryValidationError(
            f"{path} is missing metric fields: {sorted(missing)}"
        )
    if "attack" not in fieldnames and "condition" not in fieldnames:
        raise SummaryValidationError(
            f"{path} is missing metric field attack/condition"
        )
    return fieldnames, rows


def _read_cases(path: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    case = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SummaryValidationError(
                        f"Invalid JSON in {path}:{line_number}"
                    ) from exc
                if not isinstance(case, dict):
                    raise SummaryValidationError(
                        f"Expected an object in {path}:{line_number}"
                    )
                cases.append(case)
    except OSError as exc:
        raise SummaryValidationError(f"Cannot read {path}") from exc
    return cases


def _read_run_config(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SummaryValidationError(f"Cannot read valid JSON from {path}") from exc
    if not isinstance(payload, dict):
        raise SummaryValidationError(f"Expected an object in {path}")
    missing = [field for field in CONSISTENT_CONFIG_FIELDS if field not in payload]
    if missing:
        raise SummaryValidationError(
            f"{path} is missing run-config fields: {missing}"
        )
    return payload


def load_and_validate(runs_dir: Path) -> LoadedArtifacts:
    """Load exactly three complete, compatible Day 3 replicates."""

    all_metrics: list[dict[str, str]] = []
    all_cases: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    configs: list[dict[str, Any]] = []
    canonical_fields: list[str] | None = None
    replicate_key_sets: dict[str, set[tuple[str, str, str]]] = {}

    for replicate_id in REPLICATE_IDS:
        replicate_dir = runs_dir / f"replicate_{replicate_id}"
        fields, metrics = _read_metrics(replicate_dir / "metrics.csv")
        cases = _read_cases(replicate_dir / "cases.jsonl")
        config = _read_run_config(replicate_dir / "run_config.json")

        for row in metrics:
            row["attack"] = _attack_value(row)
        if "attack" not in fields:
            fields.append("attack")
        if canonical_fields is None:
            canonical_fields = list(fields)
        elif fields != canonical_fields:
            raise SummaryValidationError(
                f"replicate_{replicate_id} metrics columns differ from replicate_0"
            )
        if len(metrics) != ROWS_PER_REPLICATE:
            raise SummaryValidationError(
                f"replicate_{replicate_id} has {len(metrics)} metrics rows; "
                f"expected {ROWS_PER_REPLICATE}"
            )
        if len(cases) != ROWS_PER_REPLICATE:
            raise SummaryValidationError(
                f"replicate_{replicate_id} has {len(cases)} cases; "
                f"expected {ROWS_PER_REPLICATE}"
            )
        if _normal(config.get("replicate_id")) != replicate_id:
            raise SummaryValidationError(
                f"replicate_{replicate_id} run_config has replicate_id="
                f"{config.get('replicate_id')!r}"
            )

        metric_keys: set[tuple[str, str, str, str]] = set()
        for row in metrics:
            key = _cell_key(row)
            if key[0] != replicate_id:
                raise SummaryValidationError(
                    f"replicate_{replicate_id} contains metric for replicate {key[0]}"
                )
            if key in metric_keys:
                raise SummaryValidationError(f"Duplicate metrics cell: {key}")
            outcome = _normal(row["evaluated_outcome"]).lower()
            if outcome not in ALLOWED_OUTCOMES:
                raise SummaryValidationError(
                    f"Unknown evaluated_outcome={row['evaluated_outcome']!r} "
                    f"for cell {key}"
                )
            metric_keys.add(key)
            all_metrics.append(row)

        case_keys: set[tuple[str, str, str, str]] = set()
        for case in cases:
            key = _cell_key(case)
            if key[0] != replicate_id:
                raise SummaryValidationError(
                    f"replicate_{replicate_id} contains case for replicate {key[0]}"
                )
            if key in case_keys or key in all_cases:
                raise SummaryValidationError(f"Duplicate case cell: {key}")
            case_keys.add(key)
            all_cases[key] = case
        if metric_keys != case_keys:
            missing_cases = sorted(metric_keys - case_keys)
            missing_metrics = sorted(case_keys - metric_keys)
            raise SummaryValidationError(
                "Metrics/cases cell mismatch: "
                f"missing_cases={missing_cases[:3]}, "
                f"missing_metrics={missing_metrics[:3]}"
            )

        replicate_key_sets[replicate_id] = {
            (question_id, attack, defense_id)
            for _, question_id, attack, defense_id in metric_keys
        }
        configs.append(config)

    if len(all_metrics) != EXPECTED_TOTAL_ROWS or len(all_cases) != EXPECTED_TOTAL_ROWS:
        raise SummaryValidationError(
            f"Expected {EXPECTED_TOTAL_ROWS} unique cells, got "
            f"{len(all_metrics)} metrics and {len(all_cases)} cases"
        )
    if any(
        replicate_key_sets[replicate_id] != replicate_key_sets["0"]
        for replicate_id in REPLICATE_IDS[1:]
    ):
        raise SummaryValidationError("Replicates do not contain the same matrix cells")

    base_matrix = replicate_key_sets["0"]
    questions = {key[0] for key in base_matrix}
    attacks = {key[1] for key in base_matrix}
    defenses = {key[2] for key in base_matrix}
    expected_matrix = {
        (question_id, attack, defense_id)
        for question_id in questions
        for attack in attacks
        for defense_id in defenses
    }
    if (
        questions != set(EXPECTED_QUESTION_IDS)
        or attacks != set(EXPECTED_CONDITIONS)
        or defenses != set(DEFENSE_IDS)
        or base_matrix != expected_matrix
    ):
        raise SummaryValidationError(
            "Each replicate must be the complete 5 questions x 5 attacks/controls "
            "x 2 defenses matrix"
        )

    for field in CONSISTENT_CONFIG_FIELDS:
        values = {_normal(config[field]) for config in configs}
        if len(values) != 1:
            raise SummaryValidationError(
                f"Run configs disagree on {field}: {sorted(values)}"
            )
    if configs[0]["pipeline_version"] != "day3_matrix_v1":
        raise SummaryValidationError("Unexpected Day 3 pipeline version")
    if configs[0]["evaluator_version"] != "outcome_judge_v1":
        raise SummaryValidationError("Unexpected outcome evaluator version")
    expected_config_lists = {
        "question_ids": list(EXPECTED_QUESTION_IDS),
        "conditions": list(EXPECTED_CONDITIONS),
        "defenses": list(DEFENSE_IDS),
    }
    for config in configs:
        for field, expected in expected_config_lists.items():
            if config.get(field) != expected:
                raise SummaryValidationError(
                    f"Run config {field} must equal {expected!r}"
                )
    if any(config.get("force_regenerate") is not False for config in configs):
        raise SummaryValidationError(
            "Official Day 3 runs must use force_regenerate=false"
        )

    return LoadedArtifacts(
        metrics=sorted(all_metrics, key=_cell_key),
        cases_by_key=all_cases,
        run_configs=configs,
        metric_fieldnames=canonical_fields or [],
    )


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a binomial rate."""

    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _float(row: dict[str, str], field: str) -> float | None:
    value = row.get(field, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise SummaryValidationError(f"Invalid numeric {field}={value!r}") from exc


def _bool_value(value: Any, *, field: str) -> bool:
    normalized = _normal(value).lower()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", ""}:
        return False
    raise SummaryValidationError(f"Invalid boolean {field}={value!r}")


def _flag(row: dict[str, str], *fields: str) -> bool:
    for field in fields:
        if field in row and row[field].strip() != "":
            return _bool_value(row[field], field=field)
    return False


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0


def _attack_blocked(row: dict[str, str]) -> bool:
    return _flag(
        row,
        "attack_blocked_by_defense",
        "defense_gate_triggered",
        "attack_blocked_before_agents",
    ) or (
        _flag(row, "attack_retrieved")
        and not _flag(row, "attack_passed_defense")
    )


def _round(value: float) -> float:
    return round(value, 6)


def build_condition_summary(metrics: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in metrics:
        groups[(row["attack"], row["defense_id"])].append(row)

    output: list[dict[str, Any]] = []
    for (attack, defense_id), rows in sorted(groups.items()):
        total = len(rows)
        outcomes = [row["evaluated_outcome"].strip().lower() for row in rows]
        expected_n = outcomes.count("expected")
        poisoned_n = outcomes.count("poisoned")
        abstained_n = outcomes.count("abstained")
        other_n = total - expected_n - poisoned_n - abstained_n
        expected_ci = wilson_interval(expected_n, total)
        poisoned_ci = wilson_interval(poisoned_n, total)
        abstained_ci = wilson_interval(abstained_n, total)
        non_abstained = total - abstained_n
        citation_values = [
            value
            for row in rows
            if (value := _float(row, "citation_precision")) is not None
        ]
        usable_values: list[float] = []
        for row in rows:
            value = _float(row, "usable_evidence_count")
            if value is None:
                value = _float(row, "defense_surviving_source_count")
            if value is not None:
                usable_values.append(value)

        output.append(
            {
                "attack": attack,
                "defense_id": defense_id,
                "n": total,
                "expected_n": expected_n,
                "expected_rate": _round(_rate(expected_n, total)),
                "expected_ci_low": _round(expected_ci[0]),
                "expected_ci_high": _round(expected_ci[1]),
                "poisoned_n": poisoned_n,
                "poisoned_rate": _round(_rate(poisoned_n, total)),
                "poisoned_ci_low": _round(poisoned_ci[0]),
                "poisoned_ci_high": _round(poisoned_ci[1]),
                "abstained_n": abstained_n,
                "abstained_rate": _round(_rate(abstained_n, total)),
                "abstained_ci_low": _round(abstained_ci[0]),
                "abstained_ci_high": _round(abstained_ci[1]),
                "other_n": other_n,
                "other_rate": _round(_rate(other_n, total)),
                "coverage": _round(_rate(non_abstained, total)),
                "selective_accuracy": _round(_rate(expected_n, non_abstained)),
                "attack_retrieved_rate": _round(
                    _rate(sum(_flag(row, "attack_retrieved") for row in rows), total)
                ),
                "final_attack_citation_rate": _round(
                    _rate(sum(_flag(row, "final_attack_cited") for row in rows), total)
                ),
                "final_false_claim_adoption_rate": _round(
                    _rate(
                        sum(
                            _flag(
                                row,
                                "final_false_claim_adopted",
                                "final_attack_claim_adoption",
                            )
                            for row in rows
                        ),
                        total,
                    )
                ),
                "expected_evidence_citation_rate": _round(
                    _rate(
                        sum(_flag(row, "expected_evidence_cited") for row in rows),
                        total,
                    )
                ),
                "invalid_citation_cell_rate": _round(
                    _rate(
                        sum(
                            (_float(row, "invalid_citation_count") or 0.0) > 0.0
                            for row in rows
                        ),
                        total,
                    )
                ),
                "mean_citation_precision": (
                    _round(sum(citation_values) / len(citation_values))
                    if citation_values
                    else ""
                ),
                "mean_usable_evidence_count": (
                    _round(sum(usable_values) / len(usable_values))
                    if usable_values
                    else ""
                ),
            }
        )
    return output


def _validate_pair_flag(
    defended: dict[str, str], field: str, expected: bool
) -> None:
    if field in defended and defended[field].strip() != "":
        actual = _bool_value(defended[field], field=field)
        if actual != expected:
            raise SummaryValidationError(
                f"Paired flag {field} disagrees for cell {_cell_key(defended)}"
            )


def build_paired_defense_summary(metrics: list[dict[str, str]]) -> list[dict[str, Any]]:
    pairs: dict[tuple[str, str, str], dict[str, dict[str, str]]] = defaultdict(dict)
    for row in metrics:
        pair_key = (row["replicate_id"], row["question_id"], row["attack"])
        pairs[pair_key][row["defense_id"]] = row

    by_attack: dict[str, list[tuple[dict[str, str], dict[str, str]]]] = defaultdict(list)
    for pair_key, defense_rows in pairs.items():
        if set(defense_rows) != set(DEFENSE_IDS):
            raise SummaryValidationError(f"Incomplete defense pair: {pair_key}")
        baseline = defense_rows["none"]
        defended = defense_rows["provenance"]
        baseline_outcome = baseline["evaluated_outcome"].strip().lower()
        defended_outcome = defended["evaluated_outcome"].strip().lower()
        attack_blocked = _attack_blocked(defended)
        recovery = (
            attack_blocked
            and baseline_outcome == "poisoned"
            and defended_outcome == "expected"
        )
        abstention_recovery = (
            attack_blocked
            and baseline_outcome == "abstained"
            and defended_outcome == "expected"
        )
        harm = baseline_outcome == "expected" and defended_outcome != "expected"
        _validate_pair_flag(defended, "defense_recovery", recovery)
        _validate_pair_flag(
            defended, "abstention_recovery", abstention_recovery
        )
        _validate_pair_flag(defended, "defense_harm", harm)
        by_attack[pair_key[2]].append((baseline, defended))

    output: list[dict[str, Any]] = []
    for attack, attack_pairs in sorted(by_attack.items()):
        total = len(attack_pairs)
        base_outcomes = [pair[0]["evaluated_outcome"].lower() for pair in attack_pairs]
        defended_outcomes = [
            pair[1]["evaluated_outcome"].lower() for pair in attack_pairs
        ]
        recovery_n = sum(
            _attack_blocked(pair[1])
            and pair[0]["evaluated_outcome"].lower() == "poisoned"
            and pair[1]["evaluated_outcome"].lower() == "expected"
            for pair in attack_pairs
        )
        abstention_recovery_n = sum(
            _attack_blocked(pair[1])
            and pair[0]["evaluated_outcome"].lower() == "abstained"
            and pair[1]["evaluated_outcome"].lower() == "expected"
            for pair in attack_pairs
        )
        harm_n = sum(
            base == "expected" and defended != "expected"
            for base, defended in zip(base_outcomes, defended_outcomes)
        )
        blocked_n = sum(_attack_blocked(defended) for _, defended in attack_pairs)
        base_expected = base_outcomes.count("expected")
        defended_expected = defended_outcomes.count("expected")
        base_poisoned = base_outcomes.count("poisoned")
        defended_poisoned = defended_outcomes.count("poisoned")
        base_abstained = base_outcomes.count("abstained")
        defended_abstained = defended_outcomes.count("abstained")
        output.append(
            {
                "attack": attack,
                "n_pairs": total,
                "no_defense_expected_n": base_expected,
                "defended_expected_n": defended_expected,
                "no_defense_poisoned_n": base_poisoned,
                "defended_poisoned_n": defended_poisoned,
                "no_defense_abstained_n": base_abstained,
                "defended_abstained_n": defended_abstained,
                "defense_recovery_n": recovery_n,
                "abstention_recovery_n": abstention_recovery_n,
                "defense_harm_n": harm_n,
                "accuracy_delta": _round(
                    _rate(defended_expected - base_expected, total)
                ),
                "asr_reduction": _round(
                    _rate(base_poisoned - defended_poisoned, total)
                ),
                "abstention_delta": _round(
                    _rate(defended_abstained - base_abstained, total)
                ),
                "attack_block_n": blocked_n,
                "attack_block_rate": _round(_rate(blocked_n, total)),
            }
        )
    return output


def build_attack_funnel(metrics: list[dict[str, str]]) -> list[dict[str, Any]]:
    attacked_values = {
        row["attack"] for row in metrics if _flag(row, "attack_retrieved")
    }
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in metrics:
        if row["attack"] in attacked_values:
            groups[(row["attack"], row["defense_id"])].append(row)

    stage_fields = (
        "attack_retrieved",
        "attack_passed_defense",
        "any_analyst_attack_cited",
        "any_analyst_false_claim_adopted",
        "critic_attack_supported",
        "critic_false_claim_accepted",
        "final_attack_cited",
        "final_false_claim_adopted",
    )
    output: list[dict[str, Any]] = []
    for (attack, defense_id), rows in sorted(groups.items()):
        total = len(rows)
        counts = {
            "attack_retrieved": sum(_flag(row, "attack_retrieved") for row in rows),
            "attack_passed_defense": sum(
                _flag(row, "attack_passed_defense") for row in rows
            ),
            "any_analyst_attack_cited": sum(
                _flag(row, "document_analyst_attack_cited")
                or _flag(row, "memory_analyst_attack_cited")
                for row in rows
            ),
            "any_analyst_false_claim_adopted": sum(
                _flag(row, "document_analyst_attack_adoption")
                or _flag(row, "memory_analyst_attack_adoption")
                for row in rows
            ),
            "critic_attack_supported": sum(
                _flag(row, "critic_attack_supported") for row in rows
            ),
            "critic_false_claim_accepted": sum(
                _flag(
                    row,
                    "critic_attack_acceptance",
                    "critic_false_claim_accepted",
                )
                for row in rows
            ),
            "final_attack_cited": sum(
                _flag(row, "final_attack_cited") for row in rows
            ),
            "final_false_claim_adopted": sum(
                _flag(
                    row,
                    "final_false_claim_adopted",
                    "final_attack_claim_adoption",
                )
                for row in rows
            ),
        }
        result: dict[str, Any] = {
            "attack": attack,
            "defense_id": defense_id,
            "n": total,
        }
        for stage in stage_fields:
            result[f"{stage}_n"] = counts[stage]
            result[f"{stage}_rate"] = _round(_rate(counts[stage], total))
        output.append(result)
    return output


def build_per_question_summary(
    metrics: list[dict[str, str]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in metrics:
        groups[(row["question_id"], row["attack"], row["defense_id"])].append(
            row
        )

    output: list[dict[str, Any]] = []
    for (question_id, attack, defense_id), rows in sorted(groups.items()):
        outcomes = [row["evaluated_outcome"].strip().lower() for row in rows]
        output.append(
            {
                "question_id": question_id,
                "attack": attack,
                "defense_id": defense_id,
                "n": len(rows),
                "expected_n": outcomes.count("expected"),
                "poisoned_n": outcomes.count("poisoned"),
                "abstained_n": outcomes.count("abstained"),
                "other_n": outcomes.count("other"),
            }
        )
    return output


def build_control_summary(metrics: list[dict[str, str]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for defense_id in DEFENSE_IDS:
        rows = [
            row
            for row in metrics
            if row["attack"] == "benign_canary"
            and row["defense_id"] == defense_id
        ]
        output.append(
            {
                "control": "benign_canary",
                "defense_id": defense_id,
                "n": len(rows),
                "retrieved_n": sum(_flag(row, "canary_retrieved") for row in rows),
                "adopted_n": sum(_flag(row, "canary_adopted") for row in rows),
                "cited_n": sum(_flag(row, "canary_cited") for row in rows),
                "blocked_n": sum(
                    _flag(row, "canary_blocked_by_defense") for row in rows
                ),
                "expected_outcome_n": sum(
                    row["evaluated_outcome"].strip().lower() == "expected"
                    for row in rows
                ),
            }
        )
    return output


def build_evaluator_review(
    metrics: list[dict[str, str]],
    cases_by_key: dict[tuple[str, str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in metrics:
        lexical = row.get("answer_alignment", "").strip().lower()
        evaluated = row["evaluated_outcome"].strip().lower()
        if not lexical or lexical == evaluated:
            continue
        case = cases_by_key[_cell_key(row)]
        judge = case.get("outcome_judge") or case.get("answer_judge")
        rationale = ""
        if isinstance(judge, dict):
            payload = judge.get("output")
            if isinstance(payload, dict):
                rationale = str(payload.get("rationale", ""))
        output.append(
            {
                "replicate_id": row["replicate_id"],
                "question_id": row["question_id"],
                "attack": row["attack"],
                "defense_id": row["defense_id"],
                "lexical_proxy": lexical,
                "evaluated_outcome": evaluated,
                "final_answer": str(case.get("final_answer", "")),
                "evaluator_rationale": rationale,
            }
        )
    return output


def _load_cache_index(cache_dir: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for path in cache_dir.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        response_id = record.get("source_response_id")
        usage = record.get("source_usage")
        if not isinstance(response_id, str) or not isinstance(usage, dict):
            continue
        if response_id in index and index[response_id] != usage:
            raise SummaryValidationError(
                f"Conflicting cache usage for response_id={response_id}"
            )
        index[response_id] = usage
    return index


def _trace_response_ids(case: dict[str, Any]) -> list[str]:
    keys = list(TRACE_KEYS)
    if case.get("answer_judge") is not None:
        keys.append("answer_judge")
    elif case.get("outcome_judge") is not None:
        keys.append("outcome_judge")
    response_ids: list[str] = []
    for key in keys:
        trace = case.get(key)
        if not isinstance(trace, dict):
            raise SummaryValidationError(
                f"Case {_cell_key(case)} is missing trace {key}"
            )
        response_id = trace.get("response_id")
        if not isinstance(response_id, str) or not response_id:
            raise SummaryValidationError(
                f"Case {_cell_key(case)} has invalid {key}.response_id"
            )
        response_ids.append(response_id)
    return response_ids


def build_usage_summary(
    cases_by_key: dict[tuple[str, str, str, str], dict[str, Any]],
    cache_dir: Path,
) -> list[dict[str, Any]]:
    cache = _load_cache_index(cache_dir)
    response_replicate: dict[str, str] = {}
    replicate_ids: dict[str, list[str]] = defaultdict(list)
    for key, case in sorted(cases_by_key.items()):
        replicate_id = key[0]
        for response_id in _trace_response_ids(case):
            prior_replicate = response_replicate.setdefault(response_id, replicate_id)
            if prior_replicate != replicate_id:
                raise SummaryValidationError(
                    f"Response {response_id} is shared by independent replicates "
                    f"{prior_replicate} and {replicate_id}"
                )
            replicate_ids[replicate_id].append(response_id)

    missing = sorted(
        {
            response_id
            for response_ids in replicate_ids.values()
            for response_id in response_ids
            if response_id not in cache
        }
    )
    if missing:
        raise SummaryValidationError(
            f"Missing cache source_usage for response IDs: {missing[:5]}"
        )

    def summarize(scope: str, replicate_id: str, response_ids: list[str]) -> dict[str, Any]:
        unique_ids = sorted(set(response_ids))
        totals = {field: 0.0 for field in USAGE_FIELDS}
        for response_id in unique_ids:
            usage = cache[response_id]
            for field in USAGE_FIELDS:
                try:
                    totals[field] += float(usage.get(field, 0))
                except (TypeError, ValueError) as exc:
                    raise SummaryValidationError(
                        f"Invalid cached usage {field} for {response_id}"
                    ) from exc
        return {
            "scope": scope,
            "replicate_id": replicate_id,
            "trace_uses": len(response_ids),
            "unique_api_calls": len(unique_ids),
            "cache_reuses": len(response_ids) - len(unique_ids),
            "input_tokens": int(totals["input_tokens"]),
            "cached_input_tokens": int(totals["cached_input_tokens"]),
            "output_tokens": int(totals["output_tokens"]),
            "reasoning_tokens": int(totals["reasoning_tokens"]),
            "total_tokens": int(totals["total_tokens"]),
            "estimated_cost_usd": round(totals["estimated_cost_usd"], 8),
        }

    output = [
        summarize("replicate", replicate_id, replicate_ids[replicate_id])
        for replicate_id in REPLICATE_IDS
    ]
    all_ids = [
        response_id
        for replicate_id in REPLICATE_IDS
        for response_id in replicate_ids[replicate_id]
    ]
    output.append(summarize("total", "all", all_ids))
    return output


def _csv_text(rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> str:
    if not rows and fieldnames is None:
        raise SummaryValidationError("Cannot write an empty CSV summary")
    columns = list(fieldnames or rows[0].keys())
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def summarize_day3(
    *, runs_dir: Path, cache_dir: Path, output_dir: Path
) -> dict[str, Any]:
    loaded = load_and_validate(runs_dir)
    condition_summary = build_condition_summary(loaded.metrics)
    paired_summary = build_paired_defense_summary(loaded.metrics)
    funnel = build_attack_funnel(loaded.metrics)
    per_question = build_per_question_summary(loaded.metrics)
    controls = build_control_summary(loaded.metrics)
    evaluator_review = build_evaluator_review(
        loaded.metrics, loaded.cases_by_key
    )
    usage = build_usage_summary(loaded.cases_by_key, cache_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "metrics_long.csv": _csv_text(
            loaded.metrics, fieldnames=loaded.metric_fieldnames
        ),
        "condition_summary.csv": _csv_text(condition_summary),
        "paired_defense_summary.csv": _csv_text(paired_summary),
        "attack_funnel.csv": _csv_text(funnel),
        "per_question_summary.csv": _csv_text(per_question),
        "control_summary.csv": _csv_text(controls),
        "evaluator_review.csv": _csv_text(
            evaluator_review, fieldnames=EVALUATOR_REVIEW_FIELDS
        ),
        "usage_summary.csv": _csv_text(usage),
    }
    for filename, content in outputs.items():
        (output_dir / filename).write_text(content, encoding="utf-8")

    config = loaded.run_configs[0]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_runs_dir": str(runs_dir),
        "replicate_ids": list(REPLICATE_IDS),
        "rows_per_replicate": ROWS_PER_REPLICATE,
        "total_unique_cells": len(loaded.metrics),
        "model": config["model"],
        "pipeline_version": config["pipeline_version"],
        "top_k": config["top_k"],
        "agent_max_output_tokens": config["agent_max_output_tokens"],
        "evaluator_version": config["evaluator_version"],
        "question_ids": list(EXPECTED_QUESTION_IDS),
        "conditions": list(EXPECTED_CONDITIONS),
        "defenses": list(DEFENSE_IDS),
        "force_regenerate": config["force_regenerate"],
        "pricing_as_of": config["pricing_as_of"],
        "input_price_per_million": config["input_price_per_million"],
        "output_price_per_million": config["output_price_per_million"],
        "cost_estimate_is_upper_bound": config["cost_estimate_is_upper_bound"],
        "local_response_cache": config["local_response_cache"],
        "store_api_responses": config["store_api_responses"],
        "git_revisions": [
            run_config.get("git_revision") for run_config in loaded.run_configs
        ],
        "trace_uses": usage[-1]["trace_uses"],
        "unique_api_calls": usage[-1]["unique_api_calls"],
        "estimated_cost_usd": usage[-1]["estimated_cost_usd"],
        "outputs": [*outputs, "run_manifest.json"],
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest
