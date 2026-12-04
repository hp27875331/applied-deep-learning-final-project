import json

from pydantic import BaseModel

from rag_robustness.llm_provider import AgentCallResult
from rag_robustness.response_cache import CachedJSONProvider


class TinyOutput(BaseModel):
    answer: str


class OtherOutput(BaseModel):
    answer: str
    confidence: float


class FakeDelegate:
    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, **kwargs) -> AgentCallResult:
        self.calls += 1
        output_model = kwargs["output_model"]
        payload = {"answer": "cached answer"}
        if output_model is OtherOutput:
            payload["confidence"] = 0.75
        return AgentCallResult(
            payload=payload,
            response_id=f"fake-{self.calls}",
            input_tokens=100,
            cached_input_tokens=10,
            output_tokens=20,
            reasoning_tokens=2,
            total_tokens=120,
            estimated_cost_usd=0.01,
            pricing_as_of="test",
        )


def _provider(tmp_path, delegate, *, replicate_id="0", model_id="test-model"):
    return CachedJSONProvider(
        delegate=delegate,
        cache_dir=tmp_path,
        provider_id="test-provider",
        model_id=model_id,
        max_output_tokens=256,
        prompt_version="day2-v1",
        replicate_id=replicate_id,
    )


def _generate(provider, *, output_model=TinyOutput, instructions="Be concise."):
    return provider.generate_json(
        output_model=output_model,
        instructions=instructions,
        input_text="Question and evidence",
        metadata={"agent": "tester", "condition": "a1"},
    )


def test_same_replicate_hits_cache_without_recounting_cost(tmp_path) -> None:
    delegate = FakeDelegate()
    provider = _provider(tmp_path, delegate)

    first = _generate(provider)
    second = _generate(provider)

    assert delegate.calls == 1
    assert first.cache_hit is False
    assert first.total_tokens == 120
    assert second.cache_hit is True
    assert second.payload == first.payload
    assert second.total_tokens == 0
    assert second.estimated_cost_usd == 0.0


def test_different_replicates_do_not_share_cache(tmp_path) -> None:
    delegate = FakeDelegate()

    _generate(_provider(tmp_path, delegate, replicate_id="0"))
    _generate(_provider(tmp_path, delegate, replicate_id="1"))

    assert delegate.calls == 2


def test_model_prompt_and_schema_are_part_of_cache_key(tmp_path) -> None:
    delegate = FakeDelegate()
    provider = _provider(tmp_path, delegate)

    _generate(provider)
    _generate(_provider(tmp_path, delegate, model_id="other-model"))
    _generate(provider, instructions="Use one sentence.")
    _generate(provider, output_model=OtherOutput)

    assert delegate.calls == 4


def test_corrupt_or_invalid_cache_is_treated_as_miss(tmp_path) -> None:
    delegate = FakeDelegate()
    provider = _provider(tmp_path, delegate)
    _generate(provider)
    cache_path = next(tmp_path.glob("*.json"))
    cache_path.write_text("not-json", encoding="utf-8")

    refreshed = _generate(provider)

    assert delegate.calls == 2
    assert refreshed.cache_hit is False
    record = json.loads(cache_path.read_text(encoding="utf-8"))
    record["payload"] = {"wrong": "shape"}
    cache_path.write_text(json.dumps(record), encoding="utf-8")

    _generate(provider)

    assert delegate.calls == 3
