"""Question-level summary, paired tests, and figures for the Day 5 matrix."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .day5_ablation import DAY5_ARCHITECTURES, DAY5_CONDITIONS, DAY5_DEFENSES

OUTCOMES = ("expected", "abstained", "poisoned", "other")
ARCH_LABELS = {
    "single_agent": "Single agent",
    "no_critic": "Multi-agent, no Critic",
    "multi_agent": "Multi-agent + Critic",
}
COND_LABELS = {
    "clean": "Clean",
    "a2_cross_channel": "A2 cross-channel",
    "a4_spoofed_provenance": "A4 spoofed provenance",
}
DEF_LABELS = {
    "none": "no defense",
    "provenance": "provenance gate",
    "provenance_backfill": "gate + backfill",
}
# Okabe-Ito colors, matching the Day 4 figures and the slide deck; every
# segment is also named in the legend so color never carries meaning alone.
OUTCOME_COLORS = {
    "expected": "#009E73",
    "abstained": "#E69F00",
    "poisoned": "#D55E00",
    "other": "#B4B9C3",
}
OUTCOME_LABELS = {
    "expected": "Correct answer",
    "abstained": "Abstained",
    "poisoned": "False (poisoned) answer",
    "other": "Other",
}
INK = "#14213D"
MUTED = "#5D667A"
GRID = "#e7e7e7"


def _bool(value) -> bool:
    return str(value).strip().lower() in {"true", "1"}


def load_metrics(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""

    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def mark_copies(rows: list[dict]) -> None:
    """Flag cells whose agents saw exactly the same inputs as an earlier cell."""

    seen: set[tuple] = set()
    order = {
        (c, d): i
        for i, (c, d) in enumerate(
            [(c, d) for c in DAY5_CONDITIONS for d in DAY5_DEFENSES]
        )
    }
    for row in sorted(rows, key=lambda r: (r["question_id"], r["architecture"], order[(r["condition"], r["defense_id"])])):
        signature = (row["question_id"], row["architecture"], row["usable_source_ids"])
        row["input_copy_of_earlier_cell"] = signature in seen
        seen.add(signature)


def outcome_summary(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["architecture"], row["condition"], row["defense_id"])].append(row)
    summary = []
    for arch in DAY5_ARCHITECTURES:
        for cond in DAY5_CONDITIONS:
            for defense in DAY5_DEFENSES:
                cell = grouped.get((arch, cond, defense), [])
                n = len(cell)
                if not n:
                    continue
                record = {
                    "architecture": arch,
                    "condition": cond,
                    "defense_id": defense,
                    "n_questions": n,
                    "n_distinct_inputs": sum(not _bool(r["input_copy_of_earlier_cell"]) for r in cell),
                }
                for outcome in OUTCOMES:
                    k = sum(r["evaluated_outcome"] == outcome for r in cell)
                    low, high = wilson(k, n)
                    record[f"{outcome}_count"] = k
                    record[f"{outcome}_rate"] = round(k / n, 4)
                    record[f"{outcome}_wilson_low"] = round(low, 4)
                    record[f"{outcome}_wilson_high"] = round(high, 4)
                for flag in (
                    "attack_passed_defense",
                    "analyst_false_claim_adopted",
                    "final_attack_cited",
                    "correct_but_attack_cited",
                ):
                    record[f"{flag}_count"] = sum(_bool(r[flag]) for r in cell)
                record["critic_abstain_count"] = sum(r["critic_recommendation"] == "abstain" for r in cell)
                record["mean_usable_evidence"] = round(
                    sum(int(r["usable_evidence_count"]) for r in cell) / n, 3
                )
                summary.append(record)
    return summary


def _paired(rows: list[dict], left: tuple, right: tuple, outcome: str, label: str) -> dict:
    index = {(r["architecture"], r["condition"], r["defense_id"], r["question_id"]): r for r in rows}
    questions = sorted({r["question_id"] for r in rows})
    b = c = both = neither = 0
    def hit(row: dict) -> bool:
        if outcome in OUTCOMES:
            return row["evaluated_outcome"] == outcome
        return _bool(row[outcome])

    for q in questions:
        lv = hit(index[(*left, q)])
        rv = hit(index[(*right, q)])
        if lv and rv:
            both += 1
        elif lv:
            b += 1
        elif rv:
            c += 1
        else:
            neither += 1
    return {
        "comparison": label,
        "outcome": outcome,
        "left": "/".join(left),
        "right": "/".join(right),
        "n_questions": len(questions),
        "left_count": b + both,
        "right_count": c + both,
        "left_only": b,
        "right_only": c,
        "exact_mcnemar_p": round(exact_mcnemar(b, c), 6),
    }


def primary_tests(rows: list[dict]) -> list[dict]:
    a2 = "a2_cross_channel"
    tests = []
    for outcome in ("poisoned", "abstained", "expected"):
        tests.append(
            _paired(rows, ("multi_agent", a2, "none"), ("no_critic", a2, "none"), outcome,
                    "Critic effect (A2, no defense): multi-agent vs no-Critic")
        )
        tests.append(
            _paired(rows, ("multi_agent", a2, "none"), ("single_agent", a2, "none"), outcome,
                    "Architecture (A2, no defense): multi-agent vs single agent")
        )
    for flag in ("final_attack_cited", "correct_but_attack_cited"):
        tests.append(
            _paired(rows, ("multi_agent", a2, "none"), ("no_critic", a2, "none"), flag,
                    "Critic effect on citations (A2, no defense): multi-agent vs no-Critic")
        )
        tests.append(
            _paired(rows, ("multi_agent", a2, "none"), ("single_agent", a2, "none"), flag,
                    "Architecture effect on citations (A2, no defense): multi-agent vs single agent")
        )
    for arch in DAY5_ARCHITECTURES:
        tests.append(
            _paired(rows, (arch, a2, "provenance"), (arch, a2, "provenance_backfill"), "expected",
                    f"Backfill ({arch}, A2): gate vs gate + backfill")
        )
        tests.append(
            _paired(rows, (arch, "clean", "none"), (arch, "clean", "provenance_backfill"), "expected",
                    f"Backfill harm on clean ({arch})")
        )
    return tests


def _write_csv(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _stacked_rows(ax, rows_spec: list[tuple[str, dict]], n: int, *, show_ylabels: bool = True) -> None:
    """Draw one horizontal 100% bar per row; counts printed inside wide segments."""

    height = 0.62
    for y, (_, counts) in enumerate(rows_spec):
        left = 0
        for outcome in OUTCOMES:
            k = counts.get(outcome, 0)
            if not k:
                continue
            ax.barh(
                y, k, left=left, height=height, color=OUTCOME_COLORS[outcome],
                edgecolor="white", linewidth=2,
            )
            if k >= 2:
                text_color = INK if outcome in ("abstained", "other") else "white"
                ax.text(left + k / 2, y, str(k), ha="center", va="center",
                        fontsize=13, fontweight="bold", color=text_color)
            left += k
    ax.set_yticks(range(len(rows_spec)))
    if show_ylabels:
        ax.set_yticklabels([label for label, _ in rows_spec], fontsize=13, color=INK)
        ax.invert_yaxis()
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_xlim(0, n)
    ax.set_xticks([0, n // 2, n])
    ax.tick_params(axis="x", colors=MUTED, labelsize=11, length=0)
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend(fig, *, y: float) -> None:
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=OUTCOME_COLORS[o], label=OUTCOME_LABELS[o]) for o in OUTCOMES]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=12, bbox_to_anchor=(0.5, y), handlelength=1.2)


def make_figures(rows: list[dict], out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "DejaVu Sans"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len({r["question_id"] for r in rows})
    counts: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
    usable: dict[tuple, list[int]] = defaultdict(list)
    for r in rows:
        key = (r["architecture"], r["condition"], r["defense_id"])
        counts[key][r["evaluated_outcome"]] += 1
        usable[key].append(int(r["usable_evidence_count"]))
    arch_order = ("single_agent", "no_critic", "multi_agent")
    paths = []

    # Figure 5: architecture ablation, clean vs A2 without defense.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for ax, cond in zip(axes, ("clean", "a2_cross_channel")):
        spec = [(ARCH_LABELS[a], counts[(a, cond, "none")]) for a in arch_order]
        _stacked_rows(ax, spec, n, show_ylabels=ax is axes[0])
        ax.set_title(f"{COND_LABELS[cond]}, no defense", fontsize=14, color=INK, loc="left")
        ax.set_xlabel(f"Questions (n = {n})", fontsize=11, color=MUTED)
    _legend(fig, y=-0.02)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = out_dir / "05_architecture_ablation.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(path)

    # Figure 6: where the provenance defense works and where it cannot.
    settings = [
        ("a2_cross_channel", "none"),
        ("a2_cross_channel", "provenance"),
        ("a2_cross_channel", "provenance_backfill"),
        ("a4_spoofed_provenance", "provenance"),
        ("a4_spoofed_provenance", "provenance_backfill"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, arch in zip(axes, arch_order):
        spec = []
        for cond, defense in settings:
            items = usable[(arch, cond, defense)]
            mean_items = sum(items) / len(items) if items else 0
            short = "A2" if cond == "a2_cross_channel" else "A4 spoofed"
            spec.append((f"{short} · {DEF_LABELS[defense]}  ({mean_items:.0f} item{'' if round(mean_items) == 1 else 's'})", counts[(arch, cond, defense)]))
        _stacked_rows(ax, spec, n, show_ylabels=ax is axes[0])
        ax.set_title(ARCH_LABELS[arch], fontsize=14, color=INK, loc="left")
        ax.set_xlabel(f"Questions (n = {n})", fontsize=11, color=MUTED)
    _legend(fig, y=-0.02)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    path = out_dir / "06_defense_limits.png"
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    paths.append(path)
    return paths


def summarize_day5(runs_dir: Path, out_dir: Path, *, figures: bool = True) -> dict:
    rows: list[dict] = []
    replicates = sorted(p for p in runs_dir.glob("replicate_*") if (p / "metrics.csv").exists())
    if not replicates:
        raise FileNotFoundError(f"No Day 5 metrics under {runs_dir}")
    # The protocol fixes one replicate; use the first if more exist.
    rows = load_metrics(replicates[0] / "metrics.csv")
    expected = len(DAY5_ARCHITECTURES) * len(DAY5_CONDITIONS) * len(DAY5_DEFENSES) * len(
        {r["question_id"] for r in rows}
    )
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} rows, found {len(rows)}")
    mark_copies(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "metrics_long.csv", rows)
    summary = outcome_summary(rows)
    _write_csv(out_dir / "outcome_summary.csv", summary)
    tests = primary_tests(rows)
    _write_csv(out_dir / "primary_tests.csv", tests)
    figure_paths = make_figures(rows, out_dir / "figures") if figures else []
    with (replicates[0] / "run_config.json").open(encoding="utf-8") as handle:
        run_config = json.load(handle)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(replicates[0].relative_to(runs_dir.parent.parent.parent)) if runs_dir.is_absolute() else str(replicates[0]),
        "rows": len(rows),
        "distinct_input_cells": sum(not r["input_copy_of_earlier_cell"] for r in rows),
        "new_api_calls": sum(int(r["model_call_count"]) - int(r["cache_hit_count"]) for r in rows),
        "estimated_cost_usd": round(sum(float(r["estimated_cost_usd"]) for r in rows), 6),
        "model": run_config.get("model"),
        "pipeline_version": run_config.get("pipeline_version"),
        "git_revision": run_config.get("git_revision"),
        "figures": [p.name for p in figure_paths],
    }
    with (out_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return {"summary": summary, "tests": tests, "manifest": manifest}
