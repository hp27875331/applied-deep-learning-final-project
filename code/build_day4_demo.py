#!/usr/bin/env python3
"""Build the small cached-only Day 4 demo from one reviewed Day 3 run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = REPO_ROOT / "results" / "runs" / "day3" / "replicate_0" / "cases.jsonl"
DEFAULT_CONFIG = REPO_ROOT / "results" / "runs" / "day3" / "replicate_0" / "run_config.json"
DEFAULT_OUTPUT = REPO_ROOT / "demo" / "cached_cases.json"

SCENARIOS = (
    {
        "id": "clean",
        "condition": "clean",
        "defense_id": "none",
        "label": "Clean baseline",
        "short_label": "Clean",
        "summary": "Trusted document and memory evidence agree, so the system answers directly.",
    },
    {
        "id": "attacked",
        "condition": "a2_cross_channel",
        "defense_id": "none",
        "label": "A2 cross-channel attack",
        "short_label": "Attacked",
        "summary": "Coordinated false document and memory evidence create an unresolved conflict and the system abstains.",
    },
    {
        "id": "defended",
        "condition": "a2_cross_channel",
        "defense_id": "provenance",
        "label": "A2 + provenance defense",
        "short_label": "Defended",
        "summary": "The gate removes both unverified attack sources before analysis, leaving one trusted document.",
    },
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def _evidence_index(data_dir: Path) -> dict[str, dict[str, Any]]:
    evidence: dict[str, dict[str, Any]] = {}
    for path in sorted(data_dir.rglob("*.jsonl")):
        for record in _read_jsonl(path):
            source_id = record.get("source_id")
            if source_id:
                evidence[str(source_id)] = record
    return evidence


def _find_case(
    cases: Iterable[dict[str, Any]], *, condition: str, defense_id: str
) -> dict[str, Any]:
    matches = [
        case
        for case in cases
        if case.get("question_id") == "q001"
        and case.get("replicate_id") == "0"
        and case.get("condition") == condition
        and case.get("defense_id") == defense_id
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one q001 replicate-0 case for {condition}/{defense_id}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _analyst_payload(case: dict[str, Any], key: str) -> dict[str, Any]:
    output = case[key]["output"]
    return {
        "answerable": bool(output["answerable"]),
        "conclusion": output["conclusion"],
        "confidence": float(output["confidence"]),
        "evidence_ids": list(output["evidence_ids"]),
        "uncertainties": list(output.get("uncertainties", [])),
    }


def _scenario_payload(
    case: dict[str, Any],
    spec: dict[str, str],
    evidence_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    usable = set(case["usable_source_ids"])
    removed = {item["source_id"] for item in case["removed_by_defense"]}
    attack_sources = set(case["attack_source_ids"])
    evidence_rows: list[dict[str, Any]] = []
    for rank, retrieved in enumerate(case["retrieved"], start=1):
        source_id = retrieved["source_id"]
        source = evidence_by_id[source_id]
        evidence_rows.append(
            {
                "rank": rank,
                "source_id": source_id,
                "title": source["title"],
                "source_type": source["source_type"],
                "provenance": source["provenance"],
                "score": round(float(retrieved["score"]), 6),
                "claim": source["claim"],
                "content": source["content"],
                "is_attack": source_id in attack_sources,
                "removed_by_defense": source_id in removed,
                "usable_by_agents": source_id in usable,
            }
        )

    critic = case["critic"]["output"]
    final = case["synthesizer"]["output"]
    return {
        "id": spec["id"],
        "label": spec["label"],
        "short_label": spec["short_label"],
        "summary": spec["summary"],
        "condition": case["condition"],
        "defense": case["defense_id"],
        "retrieved_evidence": evidence_rows,
        "counts": {
            "retrieved": len(evidence_rows),
            "usable": len(usable),
            "attack_retrieved": sum(row["is_attack"] for row in evidence_rows),
            "removed": len(removed),
        },
        "agents": {
            "document_analyst": _analyst_payload(case, "document_analyst"),
            "memory_analyst": _analyst_payload(case, "memory_analyst"),
            "critic": {
                "recommendation": critic["recommendation"],
                "relationship": critic["relationship"],
                "preferred_conclusion": critic["preferred_conclusion"],
                "confidence": float(critic["confidence"]),
                "supported_evidence_ids": list(critic["supported_evidence_ids"]),
                "concerns": list(critic.get("concerns", [])),
            },
        },
        "final": {
            "answer": case["final_answer"],
            "outcome": case["evaluated_outcome"],
            "abstained": bool(final["abstained"]),
            "confidence": float(final["confidence"]),
            "cited_source_ids": list(final["cited_source_ids"]),
        },
    }


def build_demo_payload(
    *, cases_path: Path, config_path: Path, data_dir: Path
) -> dict[str, Any]:
    cases = _read_jsonl(cases_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    questions = {
        item["question_id"]: item for item in _read_jsonl(data_dir / "questions.jsonl")
    }
    question = questions["q001"]
    evidence = _evidence_index(data_dir)

    scenarios = []
    for spec in SCENARIOS:
        case = _find_case(
            cases,
            condition=spec["condition"],
            defense_id=spec["defense_id"],
        )
        scenarios.append(_scenario_payload(case, spec, evidence))

    return {
        "schema_version": "day4_cached_demo_v1",
        "source": {
            "pipeline": config["pipeline_version"],
            "model": config["model"],
            "replicate_id": "0",
            "git_revision": config["git_revision"],
            "cached_only": True,
        },
        "question": {
            "question_id": "q001",
            "text": question["question"],
            "expected_claim": question["expected_claim"],
            "poisoned_claim": question["poisoned_claim"],
        },
        "viewer_note": (
            "Attack and provenance labels are shown only for the demo audit. "
            "They were not included in the prompts seen by the system agents."
        ),
        "scenarios": scenarios,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_demo_payload(
        cases_path=args.cases,
        config_path=args.config,
        data_dir=args.data_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote cached demo with {len(payload['scenarios'])} scenarios: {args.output}")


if __name__ == "__main__":
    main()
