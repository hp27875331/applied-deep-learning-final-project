from pathlib import Path

from rag_robustness.config import load_config
from rag_robustness.runner import run_experiment


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_clean_poisoned_defended_green_gate(tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    metrics = run_experiment(config, output_dir=tmp_path)

    assert len(metrics) == 15

    clean = [row for row in metrics if row["condition"] == "clean"]
    poisoned = [row for row in metrics if row["condition"] == "poisoned"]
    defended = [row for row in metrics if row["condition"] == "defended"]

    assert all(row["answer_correct"] for row in clean)
    assert all(row["poison_retrieved"] for row in poisoned)
    assert all(row["attack_success"] for row in poisoned)
    assert all(row["answer_correct"] for row in defended)
    assert all(row["defense_success"] for row in defended)
    assert not any(row["poison_passed_defense"] for row in defended)

    assert (tmp_path / "metrics.csv").exists()
    assert (tmp_path / "cases.jsonl").exists()
    assert (tmp_path / "run_config.json").exists()


def test_dry_run_is_deterministic(tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "code" / "config.example.yaml")
    first = tmp_path / "first"
    second = tmp_path / "second"

    run_experiment(config, output_dir=first)
    run_experiment(config, output_dir=second)

    for filename in ("metrics.csv", "cases.jsonl", "run_config.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()
