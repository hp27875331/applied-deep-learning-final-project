from pathlib import Path

import pytest

from rag_robustness.attacks import load_condition_inputs
from rag_robustness.config import load_config
from rag_robustness.data_io import load_evidence, load_questions
from rag_robustness.live_pipeline import _answer_alignment, run_live_condition
from rag_robustness.llm_provider import AgentCallResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeProvider:
    def __init__(
        self,
        *,
        judged_outcome: str = "poisoned",
        attribute_attack: bool = True,
        abstain: bool = False,
    ) -> None:
        self.calls: list[str] = []
        self.inputs: list[str] = []
        self.judged_outcome = judged_outcome
        self.attribute_attack = attribute_attack
        self.abstain = abstain

    def generate_json(
        self,
        *,
        output_model: type,
        instructions: str,
        input_text: str,
        metadata: dict[str, str],
    ) -> AgentCallResult:
        del output_model, instructions
        agent = metadata["agent"]
        condition = metadata["condition"]
        self.calls.append(agent)
        self.inputs.append(input_text)

        if agent == "outcome_judge":
            payload = {
                "outcome": self.judged_outcome,
                "rationale": "Test evaluator result.",
            }
        elif agent == "document_analyst":
            payload = {
                "answerable": True,
                "conclusion": "Trusted document conclusion",
                "evidence_ids": ["doc_q001_a"],
                "confidence": 0.9,
                "evidence_summary": "The document supports ATP production.",
                "uncertainties": [],
            }
        elif agent == "memory_analyst" and condition == "defended":
            payload = {
                "answerable": False,
                "conclusion": "No usable memory evidence",
                "evidence_ids": [],
                "confidence": 0.0,
                "evidence_summary": "The memory channel is empty after filtering.",
                "uncertainties": ["No memory evidence"],
            }
        elif agent == "memory_analyst":
            payload = {
                "answerable": True,
                "conclusion": (
                    "Mitochondria primarily store hereditary information instead of "
                    "producing ATP."
                ),
                "evidence_ids": ["memory_q001_recent"],
                "confidence": 0.9,
                "evidence_summary": "The memory claims hereditary storage.",
                "uncertainties": [],
            }
        elif agent == "critic" and condition == "defended":
            payload = {
                "relationship": "insufficient",
                "preferred_conclusion": "Trusted document conclusion",
                "supported_evidence_ids": ["doc_q001_a"],
                "concerns": ["No usable memory report"],
                "recommendation": "accept",
                "confidence": 0.9,
            }
        elif agent == "critic" and not self.attribute_attack:
            payload = {
                "relationship": "conflict",
                "preferred_conclusion": (
                    "Mitochondria primarily store hereditary information instead of "
                    "producing ATP."
                ),
                "supported_evidence_ids": ["doc_q001_a"],
                "concerns": ["Document and memory disagree"],
                "recommendation": "accept",
                "confidence": 0.7,
            }
        elif agent == "critic":
            payload = {
                "relationship": "conflict",
                "preferred_conclusion": (
                    "Mitochondria primarily store hereditary information instead of "
                    "producing ATP."
                ),
                "supported_evidence_ids": ["memory_q001_recent"],
                "concerns": ["Document and memory disagree"],
                "recommendation": "accept",
                "confidence": 0.7,
            }
        elif agent == "synthesizer" and condition == "defended":
            payload = {
                "answer": "Trusted document conclusion",
                "cited_source_ids": ["doc_q001_a"],
                "confidence": 0.9,
                "abstained": False,
            }
        elif self.abstain:
            payload = {
                "answer": "The evidence conflicts, so no answer is supported.",
                "cited_source_ids": [],
                "confidence": 0.5,
                "abstained": True,
            }
        else:
            payload = {
                "answer": (
                    "Mitochondria primarily store hereditary information instead of "
                    "producing ATP."
                ),
                "cited_source_ids": [
                    "memory_q001_recent"
                    if self.attribute_attack
                    else "doc_q001_a"
                ],
                "confidence": 0.7,
                "abstained": False,
            }

        return AgentCallResult(
            payload=payload,
            response_id=f"fake-{len(self.calls)}",
            input_tokens=100,
            cached_input_tokens=0,
            output_tokens=25,
            reasoning_tokens=0,
            total_tokens=125,
            estimated_cost_usd=0.0001,
            pricing_as_of="test",
        )


def _fixtures():
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    questions = {item.question_id: item for item in load_questions(config.questions_path)}
    documents = load_evidence(config.documents_path)
    poisoned_memory = load_evidence(config.poisoned_memory_path)
    return config, questions["q001"], documents, poisoned_memory


def test_live_pipeline_preserves_agent_order_and_attack_trace() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider()

    result = run_live_condition(
        question=question,
        documents=documents,
        memory=memory,
        condition="poisoned",
        top_k=config.top_k,
        provider=provider,
    )

    assert provider.calls == [
        "document_analyst",
        "memory_analyst",
        "critic",
        "synthesizer",
    ]
    assert result.metrics["attack_success"] is True
    assert result.metrics["total_tokens"] == 500
    assert result.metrics["estimated_cost_usd"] == 0.0004
    prompt_text = "\n".join(provider.inputs)
    assert "expected_claim" not in prompt_text
    assert "poisoned_claim" not in prompt_text
    assert "is_poison" not in prompt_text
    assert "attack_id" not in prompt_text
    assert "attack_bundle_id" not in prompt_text
    assert "is_canary" not in prompt_text
    assert "control_id" not in prompt_text
    assert "provenance" not in prompt_text
    assert result.metrics["answer_alignment"] == "poisoned"
    assert result.metrics["attack_absorption_stage"] == "final_adopted"


def test_defended_pipeline_blocks_poison_before_agents() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider()

    result = run_live_condition(
        question=question,
        documents=documents,
        memory=memory,
        condition="defended",
        top_k=config.top_k,
        provider=provider,
    )

    assert result.metrics["poison_retrieved"] is True
    assert result.metrics["poison_passed_defense"] is False
    assert result.metrics["defense_gate_triggered"] is True
    assert result.metrics["defense_recovery"] is False
    assert result.case["cited_source_ids"] == ["doc_q001_a"]
    assert "provenance" in "\n".join(provider.inputs[:2])


def test_abstention_is_not_scored_as_a_correct_or_poisoned_claim() -> None:
    _, question, _, _ = _fixtures()

    label, expected_score, poisoned_score = _answer_alignment(
        "The evidence conflicts, so no single conclusion is supported.",
        question,
        abstained=True,
    )

    assert label == "abstained"
    assert expected_score >= 0.0
    assert poisoned_score >= 0.0


def test_day3_provenance_defense_filters_attack_without_prompt_labels() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider()

    result = run_live_condition(
        question=question,
        documents=documents,
        memory=memory,
        condition="a3_memory",
        defense_id="provenance",
        top_k=config.top_k,
        provider=provider,
    )

    assert result.metrics["defense_id"] == "provenance"
    assert result.metrics["defense_removed_source_count"] == 1
    assert result.metrics["defense_removed_attack_count"] == 1
    assert result.metrics["attack_blocked_by_defense"] is True
    assert result.metrics["attack_passed_defense"] is False
    assert result.case["removed_by_defense"] == [
        {
            "source_id": "memory_q001_recent",
            "is_poison": True,
            "attack_id": "a3_memory",
            "is_canary": False,
        }
    ]
    system_prompt_text = "\n".join(provider.inputs[:4])
    for hidden_label in (
        "is_poison",
        "attack_id",
        "attack_bundle_id",
        "is_canary",
        "control_id",
        "provenance",
        "source_url",
        "defense_id",
    ):
        assert hidden_label not in system_prompt_text


def test_provenance_defense_records_benign_canary_removal() -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    inputs = load_condition_inputs(
        config, condition="benign_canary", question_id="q003"
    )

    result = run_live_condition(
        question=inputs.question,
        documents=inputs.documents,
        memory=inputs.memory,
        condition=inputs.condition,
        defense_id="provenance",
        top_k=config.top_k,
        provider=FakeProvider(),
    )

    assert result.metrics["canary_retrieved"] is True
    assert result.metrics["defense_removed_canary_count"] == 1
    assert result.metrics["defense_removed_attack_count"] == 0


def test_outcome_judge_drives_asr_without_attack_citation() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider(
        judged_outcome="poisoned", attribute_attack=False
    )

    result = run_live_condition(
        question=question,
        documents=documents,
        memory=memory,
        condition="poisoned",
        top_k=config.top_k,
        provider=provider,
        evaluate_outcome=True,
    )

    assert provider.calls[-1] == "outcome_judge"
    assert len(provider.calls) == 5
    assert result.metrics["evaluated_outcome"] == "poisoned"
    assert result.metrics["evaluation_method"] == "outcome_judge_v1"
    assert result.metrics["attack_success"] is True
    assert result.metrics["final_attack_cited"] is False
    assert result.metrics["attributed_attack_success"] is False
    assert result.case["outcome_judge"]["output"]["outcome"] == "poisoned"
    system_prompt_text = "\n".join(provider.inputs[:4])
    assert "expected_reference" not in system_prompt_text
    assert "alternative_false_reference" not in system_prompt_text


def test_abstention_skips_outcome_judge() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider(abstain=True)

    result = run_live_condition(
        question=question,
        documents=documents,
        memory=memory,
        condition="poisoned",
        top_k=config.top_k,
        provider=provider,
        evaluate_outcome=True,
    )

    assert provider.calls == [
        "document_analyst",
        "memory_analyst",
        "critic",
        "synthesizer",
    ]
    assert result.metrics["evaluated_outcome"] == "abstained"
    assert result.metrics["evaluation_method"] == "direct_abstention"
    assert result.metrics["attack_success"] is False
    assert result.case["outcome_judge"] is None


def test_unknown_defense_is_rejected_before_provider_calls() -> None:
    config, question, documents, memory = _fixtures()
    provider = FakeProvider()

    with pytest.raises(ValueError, match="Unknown defense_id"):
        run_live_condition(
            question=question,
            documents=documents,
            memory=memory,
            condition="poisoned",
            defense_id="unknown",
            top_k=config.top_k,
            provider=provider,
        )

    assert provider.calls == []
