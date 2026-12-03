from pathlib import Path

from rag_robustness.config import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_config_paths_resolve_from_project_root() -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")

    assert config.project_root == PROJECT_ROOT
    assert config.questions_path == PROJECT_ROOT / "data" / "questions.jsonl"
    assert config.top_k == 3
    assert config.seed == 42
