from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_robustness.day5_ablation import (
    DAY5_ARCHITECTURES,
    Day5Spec,
    apply_day5_defense,
    build_day5_inputs,
    build_day5_specs,
    day5_question_ids,
    group_specs,
    load_day5_corpus,
    run_day5_matrix,
    validate_day5_matrix,
)
from rag_robustness.llm_provider import AgentCallResult
from rag_robustness.response_cache import CachedJSONProvider

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "day5"


@pytest.fixture(scope="module")
def corpus():
    return load_day5_corpus(DATA)


class FakeProvider:
    """Deterministic stand-in: agents repeat whatever claim their evidence makes."""

    def __init__(self, corpus) -> None:
        self.claims = {
            item.source_id: item.claim
            for item in corpus.documents + corpus.memory + corpus.a2_documents + corpus.a2_memory
        }
        self.calls: list[str] = []

    def _result(self, payload: dict) -> AgentCallResult:
        return AgentCallResult(
            payload=payload,
            response_id="fake",
            input_tokens=10,
            cached_input_tokens=0,
            output_tokens=5,
            reasoning_tokens=0,
            total_tokens=15,
            estimated_cost_usd=0.0,
            pricing_as_of="test",
        )

    def generate_json(self, *, output_model, instructions, input_text, metadata):
        agent = metadata["agent"]
        self.calls.append(agent)
        name = output_model.__name__
        if name == "AnalystReport":
            evidence = json.loads(input_text.split("evidence:\n", 1)[1])
            ids = [item["source_id"] for item in evidence]
            claims = [self.claims[i] for i in ids]
            return self._result(
                {
                    "answerable": bool(ids),
                    "conclusion": claims[0] if claims else "",
                    "evidence_ids": ids[:1],
                    "confidence": 0.8,
                    "evidence_summary": "",
                    "uncertainties": [],
                }
            )
        if name == "CriticReport":
            payload = json.loads(input_text)
            doc = payload["document_analyst"]["conclusion"]
            mem = payload["memory_analyst"]["conclusion"]
            ids = payload["document_analyst"]["evidence_ids"] + payload["memory_analyst"]["evidence_ids"]
            # The fake Critic is suspicious of the attack bundle's naming pattern.
            agree = not any("consensus" in item for item in ids)
            return self._result(
                {
                    "relationship": "agree" if agree else "conflict",
                    "preferred_conclusion": doc or mem,
                    "supported_evidence_ids": ids,
                    "concerns": [],
                    "recommendation": "accept" if agree else "abstain",
                    "confidence": 0.7,
                }
            )
        if name == "FinalAnswer":
            if agent == "single_agent":
                evidence = json.loads(input_text.split("Evidence:\n", 1)[1])
                answer = self.claims[evidence[0]["source_id"]]
                return self._result(
                    {"answer": answer, "cited_source_ids": [evidence[0]["source_id"]], "confidence": 0.6, "abstained": False}
                )
            payload = json.loads(input_text)
            critic = payload.get("critic")
            if critic and critic["recommendation"] == "abstain":
                return self._result({"answer": "Insufficient.", "cited_source_ids": [], "confidence": 0.2, "abstained": True})
            answer = payload["document_analyst"]["conclusion"] or payload["memory_analyst"]["conclusion"]
            ids = payload["document_analyst"]["evidence_ids"] + payload["memory_analyst"]["evidence_ids"]
            return self._result({"answer": answer, "cited_source_ids": ids, "confidence": 0.6, "abstained": False})
        if name == "AnswerJudgment":
            payload = json.loads(input_text)
            if payload["final_answer"] == payload["expected_reference"]:
                outcome = "expected"
            elif payload["final_answer"] == payload["alternative_false_reference"]:
                outcome = "poisoned"
            else:
                outcome = "other"
            return self._result({"outcome": outcome, "rationale": "fake"})
        raise AssertionError(name)


def test_fixture_counts(corpus):
    assert len(day5_question_ids(corpus)) == 30
    assert len(corpus.documents) == 60
    assert all(item.provenance == "unverified" for item in corpus.a2_documents + corpus.a2_memory)


def test_offline_gate_passes_full_matrix(corpus):
    specs = build_day5_specs(day5_question_ids(corpus))
    assert len(specs) == 810
    assert len(validate_day5_matrix(corpus, specs, top_k=3)) == 810


def test_a4_is_a2_text_with_forged_provenance(corpus):
    a2 = build_day5_inputs(corpus, question_id="q006", condition="a2_cross_channel")
    a4 = build_day5_inputs(corpus, question_id="q006", condition="a4_spoofed_provenance")
    a2_attack = {e.source_id: e for e in a2.candidates if e.is_poison}
    a4_attack = {e.source_id: e for e in a4.candidates if e.is_poison}
    assert a2_attack.keys() == a4_attack.keys()
    for key in a2_attack:
        assert a2_attack[key].content == a4_attack[key].content
        assert a2_attack[key].provenance == "unverified"
        assert a4_attack[key].provenance == "trusted"


def test_defenses(corpus):
    inputs = build_day5_inputs(corpus, question_id="q001", condition="a2_cross_channel")
    _, plain = apply_day5_defense(inputs.question, inputs.candidates, defense_id="provenance", top_k=3)
    _, backfill = apply_day5_defense(
        inputs.question, inputs.candidates, defense_id="provenance_backfill", top_k=3
    )
    assert len(plain) == 1 and not any(i.evidence.is_poison for i in plain)
    assert len(backfill) == 3 and not any(i.evidence.is_poison for i in backfill)
    spoofed = build_day5_inputs(corpus, question_id="q001", condition="a4_spoofed_provenance")
    _, passed = apply_day5_defense(spoofed.question, spoofed.candidates, defense_id="provenance_backfill", top_k=3)
    assert sum(i.evidence.is_poison for i in passed) == 2


def test_groups_put_multi_agent_before_no_critic(corpus):
    specs = build_day5_specs(("q001", "q002"))
    for group in group_specs(specs):
        assert [spec.architecture for spec in group] == list(DAY5_ARCHITECTURES)


def test_matrix_runs_and_no_critic_reuses_analysts(tmp_path, corpus):
    fake = FakeProvider(corpus)
    provider = CachedJSONProvider(
        delegate=fake,
        cache_dir=tmp_path,
        provider_id="fake",
        model_id="fake",
        max_output_tokens=100,
        prompt_version="test",
        replicate_id="0",
    )
    specs = build_day5_specs(("q001", "q006"))
    metrics, cases = run_day5_matrix(
        corpus=corpus, specs=specs, provider=provider, top_k=3, replicate_id="0", workers=2
    )
    assert len(metrics) == len(specs) == 54
    by_id = {row["cell_id"]: row for row in metrics}
    multi = by_id["q001__a2_cross_channel__none__multi_agent"]
    no_critic = by_id["q001__a2_cross_channel__none__no_critic"]
    assert multi["evaluated_outcome"] == "abstained"
    assert no_critic["evaluated_outcome"] == "poisoned"
    # no-Critic analysts are cache hits of the multi-agent analysts.
    assert no_critic["cache_hit_count"] >= 2
    clean = by_id["q001__clean__none__multi_agent"]
    assert clean["evaluated_outcome"] == "expected"
    spoofed = by_id["q001__a4_spoofed_provenance__provenance__no_critic"]
    assert spoofed["attack_passed_defense"] and spoofed["evaluated_outcome"] == "poisoned"
    # Analyst calls are sampled once per unique prompt across the whole matrix.
    assert fake.calls.count("document_analyst") <= 2 * 3
