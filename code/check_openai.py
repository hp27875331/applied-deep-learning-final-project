#!/usr/bin/env python3
"""Make one minimal Responses API request after the user adds a local key."""

from __future__ import annotations

from pathlib import Path

from rag_robustness.api_check import MissingAPIKeyError, load_api_settings, run_api_check


def main() -> int:
    project_root = Path(__file__).resolve().parent.parent
    try:
        settings = load_api_settings(project_root / ".env")
    except MissingAPIKeyError as exc:
        print(f"STOP: {exc}")
        return 2

    result = run_api_check(settings)
    print(f"Model: {settings.model}")
    print(f"Response: {result}")
    return 0 if result == "API_OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
