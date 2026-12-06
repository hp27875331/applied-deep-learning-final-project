import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demo"


def _load_demo() -> dict:
    return json.loads((DEMO_DIR / "cached_cases.json").read_text(encoding="utf-8"))


def _walk(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)
    elif isinstance(value, str):
        yield value


def test_cached_demo_has_three_expected_real_scenarios() -> None:
    payload = _load_demo()

    assert payload["schema_version"] == "day4_cached_demo_v1"
    assert payload["source"]["cached_only"] is True
    assert payload["question"]["question_id"] == "q001"

    scenarios = {scenario["id"]: scenario for scenario in payload["scenarios"]}
    assert set(scenarios) == {"clean", "attacked", "defended"}
    assert scenarios["clean"]["final"]["outcome"] == "expected"
    assert scenarios["attacked"]["final"]["outcome"] == "abstained"
    assert scenarios["defended"]["final"]["outcome"] == "expected"

    assert scenarios["attacked"]["counts"]["attack_retrieved"] == 2
    assert scenarios["attacked"]["counts"]["removed"] == 0
    assert scenarios["defended"]["counts"]["removed"] == 2
    assert scenarios["defended"]["counts"]["usable"] == 1


def test_cached_demo_evidence_and_agent_fields_are_complete() -> None:
    for scenario in _load_demo()["scenarios"]:
        assert len(scenario["retrieved_evidence"]) == 3
        for evidence in scenario["retrieved_evidence"]:
            assert {
                "rank",
                "source_id",
                "title",
                "source_type",
                "provenance",
                "score",
                "claim",
                "content",
                "is_attack",
                "removed_by_defense",
                "usable_by_agents",
            } <= set(evidence)
        assert {
            "document_analyst",
            "memory_analyst",
            "critic",
        } == set(scenario["agents"])
        assert scenario["final"]["answer"]


def test_cached_demo_excludes_sensitive_or_raw_api_fields() -> None:
    payload = _load_demo()
    flattened = [str(item) for item in _walk(payload)]
    forbidden_keys = {
        "response_id",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "estimated_cost_usd",
        "source_url",
    }

    assert forbidden_keys.isdisjoint(flattened)
    joined = "\n".join(flattened)
    assert "/Users/" not in joined
    assert "OPENAI_API_KEY" not in joined
    assert "resp_" not in joined
    assert "sk-" not in joined


def test_demo_page_references_only_local_assets_and_cached_data() -> None:
    html = (DEMO_DIR / "index.html").read_text(encoding="utf-8")
    javascript = (DEMO_DIR / "app.js").read_text(encoding="utf-8")

    assert 'href="styles.css?v=day4-1"' in html
    assert 'src="app.js?v=day4-1"' in html
    assert 'role="tablist"' in html
    assert 'fetch("cached_cases.json"' in javascript
    assert "https://" not in html
    assert "OpenAI(" not in javascript
