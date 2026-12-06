import csv
from pathlib import Path

import pytest

from rag_robustness.day4_figures import (
    FigureDataError,
    a2_question_data,
    attack_funnel_series,
    condition_points,
    defense_tradeoff_data,
    generate_day4_figures,
    load_day4_data,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DAY3_DIR = REPO_ROOT / "results" / "day3"


def test_reviewed_inputs_produce_expected_figure_data() -> None:
    data = load_day4_data(DAY3_DIR)

    points = condition_points(data)
    a2_none = next(
        row
        for row in points
        if row["condition"] == "a2_cross_channel" and row["defense"] == "none"
    )
    a2_defended = next(
        row
        for row in points
        if row["condition"] == "a2_cross_channel"
        and row["defense"] == "provenance"
    )
    assert len(points) == 10
    assert a2_none["rate"] == pytest.approx(7 / 15, abs=1e-6)
    assert a2_defended["rate"] == 1.0

    funnel = attack_funnel_series(data)
    assert funnel["a2_cross_channel"]["citation"] == pytest.approx(
        [1.0, 1.0, 8 / 15, 8 / 15], abs=1e-6
    )
    assert funnel["a2_cross_channel"]["adoption"] == pytest.approx(
        [12 / 15, 0.0, 0.0], abs=1e-6
    )

    tradeoff = defense_tradeoff_data(data)
    assert [row["block_rate"] for row in tradeoff["attacks"]] == [1.0] * 3
    assert [row["n"] for row in tradeoff["attacks"]] == [15] * 3
    assert tradeoff["canary"]["none"]["Adopted"] == pytest.approx(12 / 15)
    assert tradeoff["canary"]["provenance"]["Expected answer"] == 1.0

    questions = a2_question_data(data)
    q001_none = next(
        row
        for row in questions
        if row["question"] == "q001" and row["defense"] == "none"
    )
    assert len(questions) == 10
    assert q001_none["expected"] == 0
    assert q001_none["abstained"] == 3


def test_load_rejects_incomplete_condition_matrix(tmp_path: Path) -> None:
    for source in DAY3_DIR.glob("*.csv"):
        (tmp_path / source.name).write_bytes(source.read_bytes())
    path = tmp_path / "condition_summary.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows[:-1])

    with pytest.raises(FigureDataError, match="complete 5 x 2 matrix"):
        load_day4_data(tmp_path)


def test_generate_writes_four_png_and_pdf_pairs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")

    paths = generate_day4_figures(DAY3_DIR, tmp_path)

    assert len(paths) == 8
    assert {path.suffix for path in paths} == {".png", ".pdf"}
    assert all(path.stat().st_size > 1_000 for path in paths)
