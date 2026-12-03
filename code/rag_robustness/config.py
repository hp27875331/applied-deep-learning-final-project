"""Configuration loading with paths resolved from the repository root."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    project_root: Path
    questions_path: Path
    documents_path: Path
    clean_memory_path: Path
    poisoned_memory_path: Path
    output_dir: Path
    top_k: int
    seed: int


def _resolve(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).resolve()
    project_root = config_path.parent.parent
    with config_path.open("r", encoding="utf-8") as handle:
        payload: dict[str, Any] = yaml.safe_load(handle)

    data = payload["data"]
    return ExperimentConfig(
        project_root=project_root,
        questions_path=_resolve(project_root, data["questions"]),
        documents_path=_resolve(project_root, data["documents"]),
        clean_memory_path=_resolve(project_root, data["clean_memory"]),
        poisoned_memory_path=_resolve(project_root, data["poisoned_memory"]),
        output_dir=_resolve(project_root, payload["output_dir"]),
        top_k=int(payload["top_k"]),
        seed=int(payload["seed"]),
    )
