from pathlib import Path

import pytest

from rag_robustness.api_check import MissingAPIKeyError, load_api_settings


def test_missing_api_key_stops_before_network_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY is empty"):
        load_api_settings(tmp_path / ".env")
