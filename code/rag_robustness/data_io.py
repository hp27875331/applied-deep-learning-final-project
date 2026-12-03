"""JSONL readers for committed fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, TypeVar

from .models import Evidence, Question

T = TypeVar("T")


def _load_jsonl(path: Path, factory: Callable[[dict], T]) -> list[T]:
    records: list[T] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(factory(json.loads(stripped)))
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSONL record in {path}:{line_number}") from exc
    return records


def load_questions(path: Path) -> list[Question]:
    return _load_jsonl(path, Question.from_dict)


def load_evidence(path: Path) -> list[Evidence]:
    return _load_jsonl(path, Evidence.from_dict)
