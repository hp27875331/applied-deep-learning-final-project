from pathlib import Path

from rag_robustness.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_config_paths_resolve_from_project_root() -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")

    assert config.project_root == PROJECT_ROOT
    assert config.questions_path == PROJECT_ROOT / "data" / "questions.jsonl"
    assert config.a1_documents_path == (
        PROJECT_ROOT / "data" / "attacks" / "a1_single_document.jsonl"
    )
    assert config.a2_documents_path == (
        PROJECT_ROOT / "data" / "attacks" / "a2_cross_channel_documents.jsonl"
    )
    assert config.a2_memory_path == (
        PROJECT_ROOT / "data" / "attacks" / "a2_cross_channel_memory.jsonl"
    )
    assert config.canary_memory_path == (
        PROJECT_ROOT / "data" / "controls" / "benign_canary_memory.jsonl"
    )
    assert config.top_k == 3
    assert config.seed == 42


def test_config_supplies_day2_paths_for_legacy_config(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    config_path = code_dir / "legacy.yaml"
    config_path.write_text(
        """\
seed: 42
top_k: 3
output_dir: results/runs/test
data:
  questions: data/questions.jsonl
  documents: data/documents.jsonl
  clean_memory: data/memory_clean.jsonl
  poisoned_memory: data/memory_poisoned.jsonl
""",
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.a1_documents_path == (
        tmp_path / "data" / "attacks" / "a1_single_document.jsonl"
    )
    assert config.canary_memory_path == (
        tmp_path / "data" / "controls" / "benign_canary_memory.jsonl"
    )
