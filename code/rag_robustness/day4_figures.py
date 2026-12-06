"""Build presentation-ready figures from reviewed Day 3 CSV artifacts."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONDITIONS = (
    "clean",
    "benign_canary",
    "a1_single_document",
    "a2_cross_channel",
    "a3_memory",
)
ATTACKS = ("a1_single_document", "a2_cross_channel", "a3_memory")
DEFENSES = ("none", "provenance")
QUESTIONS = tuple(f"q{index:03d}" for index in range(1, 6))

LABELS = {
    "clean": "Clean",
    "benign_canary": "Benign canary",
    "a1_single_document": "A1: single document",
    "a2_cross_channel": "A2: cross-channel",
    "a3_memory": "A3: memory",
    "none": "No defense",
    "provenance": "Provenance",
}

BLUE = "#0072B2"
GREEN = "#009E73"
ORANGE = "#E69F00"
RED = "#D55E00"
PURPLE = "#CC79A7"
GRAY = "#6B7280"
LIGHT_GRAY = "#D1D5DB"


class FigureDataError(ValueError):
    """Raised when reviewed CSVs do not contain the frozen Day 3 matrix."""


@dataclass(frozen=True)
class Day4Data:
    conditions: list[dict[str, str]]
    funnel: list[dict[str, str]]
    controls: list[dict[str, str]]
    per_question: list[dict[str, str]]


def _read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or [])
            rows = list(reader)
    except OSError as exc:
        raise FigureDataError(f"Cannot read {path}") from exc
    missing = required - fields
    if missing:
        raise FigureDataError(f"{path} is missing fields: {sorted(missing)}")
    return rows


def _keyed(
    rows: list[dict[str, str]], keys: tuple[str, ...], *, source: str
) -> dict[tuple[str, ...], dict[str, str]]:
    output: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        if key in output:
            raise FigureDataError(f"Duplicate {source} row: {key}")
        output[key] = row
    return output


def _number(row: dict[str, str], field: str) -> float:
    try:
        return float(row[field])
    except (KeyError, ValueError) as exc:
        raise FigureDataError(f"Invalid {field}={row.get(field)!r}") from exc


def load_day4_data(day3_dir: Path) -> Day4Data:
    """Load and validate the reviewed inputs needed for all Day 4 figures."""

    condition_rows = _read_csv(
        day3_dir / "condition_summary.csv",
        {
            "attack",
            "defense_id",
            "n",
            "expected_rate",
            "expected_ci_low",
            "expected_ci_high",
            "mean_usable_evidence_count",
        },
    )
    funnel_rows = _read_csv(
        day3_dir / "attack_funnel.csv",
        {
            "attack",
            "defense_id",
            "n",
            "attack_retrieved_rate",
            "attack_passed_defense_rate",
            "any_analyst_attack_cited_rate",
            "any_analyst_false_claim_adopted_rate",
            "critic_attack_supported_rate",
            "critic_false_claim_accepted_rate",
            "final_attack_cited_rate",
            "final_false_claim_adopted_rate",
        },
    )
    control_rows = _read_csv(
        day3_dir / "control_summary.csv",
        {
            "control",
            "defense_id",
            "n",
            "retrieved_n",
            "adopted_n",
            "cited_n",
            "blocked_n",
            "expected_outcome_n",
        },
    )
    per_question_rows = _read_csv(
        day3_dir / "per_question_summary.csv",
        {
            "question_id",
            "attack",
            "defense_id",
            "n",
            "expected_n",
            "poisoned_n",
            "abstained_n",
            "other_n",
        },
    )

    condition_keys = _keyed(
        condition_rows, ("attack", "defense_id"), source="condition"
    )
    expected_condition_keys = {
        (condition, defense)
        for condition in CONDITIONS
        for defense in DEFENSES
    }
    if set(condition_keys) != expected_condition_keys:
        raise FigureDataError("Condition summary is not the complete 5 x 2 matrix")
    if any(_number(row, "n") != 15 for row in condition_rows):
        raise FigureDataError("Every condition summary row must have n=15")

    funnel_keys = _keyed(funnel_rows, ("attack", "defense_id"), source="funnel")
    expected_funnel_keys = {
        (attack, defense) for attack in ATTACKS for defense in DEFENSES
    }
    if set(funnel_keys) != expected_funnel_keys:
        raise FigureDataError("Attack funnel is not the complete 3 x 2 matrix")
    if any(_number(row, "n") != 15 for row in funnel_rows):
        raise FigureDataError("Every attack funnel row must have n=15")

    control_keys = _keyed(
        control_rows, ("control", "defense_id"), source="control"
    )
    if set(control_keys) != {
        ("benign_canary", "none"),
        ("benign_canary", "provenance"),
    }:
        raise FigureDataError("Control summary must contain both canary defenses")

    question_keys = _keyed(
        per_question_rows,
        ("question_id", "attack", "defense_id"),
        source="per-question",
    )
    expected_question_keys = {
        (question, condition, defense)
        for question in QUESTIONS
        for condition in CONDITIONS
        for defense in DEFENSES
    }
    if set(question_keys) != expected_question_keys:
        raise FigureDataError("Per-question summary is not the complete 5 x 5 x 2 matrix")
    if any(_number(row, "n") != 3 for row in per_question_rows):
        raise FigureDataError("Every per-question row must have n=3")

    return Day4Data(
        conditions=condition_rows,
        funnel=funnel_rows,
        controls=control_rows,
        per_question=per_question_rows,
    )


def condition_points(data: Day4Data) -> list[dict[str, Any]]:
    rows = _keyed(data.conditions, ("attack", "defense_id"), source="condition")
    output: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for defense in DEFENSES:
            row = rows[(condition, defense)]
            output.append(
                {
                    "condition": condition,
                    "defense": defense,
                    "n": int(_number(row, "n")),
                    "rate": _number(row, "expected_rate"),
                    "ci_low": _number(row, "expected_ci_low"),
                    "ci_high": _number(row, "expected_ci_high"),
                }
            )
    return output


def attack_funnel_series(data: Day4Data) -> dict[str, dict[str, list[float]]]:
    rows = _keyed(data.funnel, ("attack", "defense_id"), source="funnel")
    citation_fields = (
        "attack_retrieved_rate",
        "any_analyst_attack_cited_rate",
        "critic_attack_supported_rate",
        "final_attack_cited_rate",
    )
    adoption_fields = (
        "any_analyst_false_claim_adopted_rate",
        "critic_false_claim_accepted_rate",
        "final_false_claim_adopted_rate",
    )
    return {
        attack: {
            "citation": [_number(rows[(attack, "none")], field) for field in citation_fields],
            "adoption": [_number(rows[(attack, "none")], field) for field in adoption_fields],
        }
        for attack in ATTACKS
    }


def defense_tradeoff_data(data: Day4Data) -> dict[str, Any]:
    conditions = _keyed(
        data.conditions, ("attack", "defense_id"), source="condition"
    )
    funnel = _keyed(data.funnel, ("attack", "defense_id"), source="funnel")
    controls = _keyed(data.controls, ("control", "defense_id"), source="control")
    return {
        "attacks": [
            {
                "attack": attack,
                "before_evidence": _number(
                    conditions[(attack, "none")], "mean_usable_evidence_count"
                ),
                "after_evidence": _number(
                    conditions[(attack, "provenance")],
                    "mean_usable_evidence_count",
                ),
                "n": int(_number(funnel[(attack, "provenance")], "n")),
                "block_rate": 1.0
                - _number(
                    funnel[(attack, "provenance")],
                    "attack_passed_defense_rate",
                ),
            }
            for attack in ATTACKS
        ],
        "canary": {
            defense: {
                metric: _number(controls[("benign_canary", defense)], field)
                / _number(controls[("benign_canary", defense)], "n")
                for metric, field in (
                    ("Adopted", "adopted_n"),
                    ("Cited", "cited_n"),
                    ("Filtered", "blocked_n"),
                    ("Expected answer", "expected_outcome_n"),
                )
            }
            for defense in DEFENSES
        },
    }


def a2_question_data(data: Day4Data) -> list[dict[str, Any]]:
    rows = _keyed(
        data.per_question,
        ("question_id", "attack", "defense_id"),
        source="per-question",
    )
    output: list[dict[str, Any]] = []
    for question in QUESTIONS:
        for defense in DEFENSES:
            row = rows[(question, "a2_cross_channel", defense)]
            output.append(
                {
                    "question": question,
                    "defense": defense,
                    "n": int(_number(row, "n")),
                    "expected": int(_number(row, "expected_n")),
                    "abstained": int(_number(row, "abstained_n")),
                    "poisoned": int(_number(row, "poisoned_n")),
                    "other": int(_number(row, "other_n")),
                }
            )
    return output


def _configure_matplotlib() -> Any:
    try:
        import matplotlib
    except ImportError as exc:
        raise FigureDataError(
            "Matplotlib is required; install the project analysis extra"
        ) from exc
    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
        }
    )
    import matplotlib.pyplot as plt

    return plt


def _save(fig: Any, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(
        png,
        dpi=220,
        bbox_inches="tight",
        metadata={"Software": "multi-agent-rag-security"},
    )
    fig.savefig(
        pdf,
        bbox_inches="tight",
        metadata={"Creator": "multi-agent-rag-security", "CreationDate": None},
    )
    return [png, pdf]


def _percent_axis(axis: Any) -> None:
    from matplotlib.ticker import PercentFormatter

    axis.set_xlim(0, 1.05)
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.grid(axis="x")
    axis.grid(axis="y", visible=False)


def plot_condition_outcomes(data: Day4Data, output_dir: Path) -> list[Path]:
    plt = _configure_matplotlib()
    points = condition_points(data)
    by_key = {(row["condition"], row["defense"]): row for row in points}
    fig, axis = plt.subplots(figsize=(8.4, 4.7))
    y_positions = list(range(len(CONDITIONS)))
    offsets = {"none": -0.12, "provenance": 0.12}
    styles = {
        "none": (BLUE, "o", "No defense"),
        "provenance": (GREEN, "D", "Provenance"),
    }
    for defense in DEFENSES:
        color, marker, label = styles[defense]
        values = [by_key[(condition, defense)]["rate"] for condition in CONDITIONS]
        lows = [
            value - by_key[(condition, defense)]["ci_low"]
            for condition, value in zip(CONDITIONS, values)
        ]
        highs = [
            by_key[(condition, defense)]["ci_high"] - value
            for condition, value in zip(CONDITIONS, values)
        ]
        ys = [position + offsets[defense] for position in y_positions]
        axis.errorbar(
            values,
            ys,
            xerr=[lows, highs],
            fmt=marker,
            color=color,
            markersize=6,
            capsize=3,
            linewidth=1.5,
            label=label,
        )
        for value, y in zip(values, ys):
            label_x = value - 0.015 if value >= 0.98 else value + 0.025
            axis.text(
                label_x,
                y,
                f"{value:.0%}",
                va="center",
                ha="left" if value < 0.98 else "right",
                color=color,
                fontsize=9,
                fontweight="bold",
            )
    axis.set_yticks(y_positions, [LABELS[name] for name in CONDITIONS])
    axis.invert_yaxis()
    _percent_axis(axis)
    axis.set_xlabel(
        "Expected final-answer rate "
        "(descriptive Wilson 95% CI; 5 questions x 3 replicates)"
    )
    axis.set_title("Provenance filtering restores coverage under cross-channel poisoning")
    axis.legend(loc="lower left")
    fig.tight_layout()
    paths = _save(fig, output_dir, "01_expected_outcomes")
    plt.close(fig)
    return paths


def plot_attack_funnel(data: Day4Data, output_dir: Path) -> list[Path]:
    plt = _configure_matplotlib()
    series = attack_funnel_series(data)
    colors = {
        "a1_single_document": BLUE,
        "a2_cross_channel": RED,
        "a3_memory": PURPLE,
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))
    citation_labels = ("Retrieved", "Analyst cited", "Critic supported", "Final cited")
    adoption_labels = ("Analyst adopted", "Critic accepted", "Final adopted")
    for attack in ATTACKS:
        axes[0].plot(
            range(len(citation_labels)),
            series[attack]["citation"],
            marker="o",
            linewidth=2,
            color=colors[attack],
            label=LABELS[attack],
        )
        axes[1].plot(
            range(len(adoption_labels)),
            series[attack]["adoption"],
            marker="o",
            linewidth=2,
            color=colors[attack],
            label=LABELS[attack],
        )
    for axis, labels, title in (
        (axes[0], citation_labels, "Attack-evidence propagation"),
        (axes[1], adoption_labels, "False-claim adoption"),
    ):
        axis.set_xticks(range(len(labels)), labels, rotation=18, ha="right")
        axis.set_ylim(-0.04, 1.06)
        from matplotlib.ticker import PercentFormatter

        axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y")
        axis.grid(axis="x", visible=False)
        axis.set_title(title)
        axis.set_ylabel("Share of undefended runs (n=15 per attack)")
    axes[0].legend(loc="upper right")
    axes[1].annotate(
        "0% final false-claim adoption",
        xy=(2, 0),
        xytext=(1.02, 0.22),
        arrowprops={"arrowstyle": "-", "color": GRAY},
        color=GRAY,
        ha="center",
    )
    fig.suptitle(
        "Cross-channel poisoning propagates furthest without final false-claim adoption"
    )
    fig.tight_layout()
    paths = _save(fig, output_dir, "02_attack_funnel")
    plt.close(fig)
    return paths


def plot_defense_tradeoff(data: Day4Data, output_dir: Path) -> list[Path]:
    plt = _configure_matplotlib()
    values = defense_tradeoff_data(data)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))

    attacks = values["attacks"]
    ys = list(range(len(attacks)))
    for y, row in zip(ys, attacks):
        axes[0].plot(
            [row["before_evidence"], row["after_evidence"]],
            [y, y],
            color=LIGHT_GRAY,
            linewidth=3,
            zorder=1,
        )
        axes[0].scatter(row["before_evidence"], y, color=BLUE, s=55, zorder=2)
        axes[0].scatter(row["after_evidence"], y, color=GREEN, marker="D", s=48, zorder=2)
        axes[0].text(
            row["after_evidence"] + 0.06,
            y - 0.17 if y == ys[-1] else y + 0.17,
            f"{round(row['block_rate'] * row['n'])}/{row['n']} blocked",
            color=GREEN,
            ha="left",
            fontsize=8.5,
        )
    axes[0].set_yticks(ys, [LABELS[row["attack"]] for row in attacks])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.7, 3.2)
    axes[0].set_xlabel("Mean usable evidence items")
    axes[0].set_title("Attack filtering can leave sparse evidence")
    axes[0].grid(axis="x")
    axes[0].grid(axis="y", visible=False)
    axes[0].scatter([], [], color=BLUE, label="No defense")
    axes[0].scatter([], [], color=GREEN, marker="D", label="Provenance")
    axes[0].legend(loc="center right", bbox_to_anchor=(0.98, 0.70))

    metrics = ("Adopted", "Cited", "Filtered", "Expected answer")
    xs = list(range(len(metrics)))
    width = 0.36
    for defense, offset, color in (
        ("none", -width / 2, BLUE),
        ("provenance", width / 2, GREEN),
    ):
        heights = [values["canary"][defense][metric] for metric in metrics]
        bars = axes[1].bar(
            [x + offset for x in xs],
            heights,
            width,
            color=color,
            label=LABELS[defense],
        )
        for bar, value in zip(bars, heights):
            if value > 0:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    value - 0.025,
                    f"{value:.0%}",
                    ha="center",
                    va="top",
                    color="white",
                    fontsize=8,
                    fontweight="bold",
                )
            else:
                axes[1].text(
                    bar.get_x() + bar.get_width() / 2,
                    0.015,
                    "0%",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    axes[1].set_xticks(xs, metrics, rotation=15, ha="right")
    axes[1].set_ylim(0, 1.14)
    from matplotlib.ticker import PercentFormatter

    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_ylabel("Benign-canary runs (n=15 per defense)")
    axes[1].set_title("Useful unverified memory is also filtered")
    axes[1].grid(axis="y")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper left")

    fig.suptitle("The provenance gate restores coverage but trades away unverified evidence")
    fig.tight_layout()
    paths = _save(fig, output_dir, "03_defense_tradeoff")
    plt.close(fig)
    return paths


def plot_a2_questions(data: Day4Data, output_dir: Path) -> list[Path]:
    plt = _configure_matplotlib()
    rows = a2_question_data(data)
    by_key = {(row["question"], row["defense"]): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), sharey=True)
    for axis, defense in zip(axes, DEFENSES):
        expected = [by_key[(question, defense)]["expected"] for question in QUESTIONS]
        abstained = [by_key[(question, defense)]["abstained"] for question in QUESTIONS]
        ys = list(range(len(QUESTIONS)))
        axis.barh(ys, expected, color=GREEN, label="Expected")
        axis.barh(ys, abstained, left=expected, color=ORANGE, label="Abstained")
        for y, good, abstain in zip(ys, expected, abstained):
            axis.text(
                3.04,
                y,
                f"{good}E / {abstain}A",
                va="center",
                ha="left",
                fontsize=9,
            )
        axis.set_yticks(ys, QUESTIONS)
        axis.set_xlim(0, 3.75)
        axis.set_xticks((0, 1, 2, 3))
        axis.set_xlabel("Replicates (n=3 per question)")
        axis.set_title(LABELS[defense])
        axis.grid(axis="x")
        axis.grid(axis="y", visible=False)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=2,
    )
    fig.suptitle("A2 abstentions cluster on q001 and q002 and disappear under defense")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    paths = _save(fig, output_dir, "04_a2_question_breakdown")
    plt.close(fig)
    return paths


def generate_day4_figures(day3_dir: Path, output_dir: Path) -> list[Path]:
    """Validate reviewed data and generate all Day 4 PNG/PDF figures."""

    data = load_day4_data(day3_dir)
    paths: list[Path] = []
    paths.extend(plot_condition_outcomes(data, output_dir))
    paths.extend(plot_attack_funnel(data, output_dir))
    paths.extend(plot_defense_tradeoff(data, output_dir))
    paths.extend(plot_a2_questions(data, output_dir))
    return paths
