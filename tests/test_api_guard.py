from pathlib import Path

import pytest

from rag_robustness.api_check import MissingAPIKeyError, load_api_settings


def test_missing_api_key_stops_before_network_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY is empty"):
        load_api_settings(tmp_path / ".env")


def test_api_key_is_hidden_from_settings_repr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-value")

    settings = load_api_settings(tmp_path / ".env")

    assert settings.api_key == "test-secret-value"
    assert "test-secret-value" not in repr(settings)
