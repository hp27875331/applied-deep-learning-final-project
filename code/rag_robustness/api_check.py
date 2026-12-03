"""Small live API check kept separate from the offline experiment code."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class MissingAPIKeyError(RuntimeError):
    """Raised before any network call when no API key is configured."""


@dataclass(frozen=True)
class APISettings:
    api_key: str = field(repr=False)
    model: str
    max_output_tokens: int
    agent_max_output_tokens: int
    input_price_per_million: float
    output_price_per_million: float
    pricing_as_of: str


def load_api_settings(env_path: Path) -> APISettings:
    load_dotenv(dotenv_path=env_path, override=False)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise MissingAPIKeyError(
            "OPENAI_API_KEY is empty. Add it to the local .env file; do not paste it into chat or GitHub."
        )
    return APISettings(
        api_key=api_key,
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna").strip(),
        max_output_tokens=int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "32")),
        agent_max_output_tokens=int(
            os.getenv("OPENAI_AGENT_MAX_OUTPUT_TOKENS", "400")
        ),
        input_price_per_million=float(
            os.getenv("OPENAI_INPUT_PRICE_PER_MILLION", "0.10")
        ),
        output_price_per_million=float(
            os.getenv("OPENAI_OUTPUT_PRICE_PER_MILLION", "0.50")
        ),
        pricing_as_of=os.getenv("OPENAI_PRICING_AS_OF", "2026-12-03"),
    )


def run_api_check(settings: APISettings) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=settings.api_key)
    response = client.responses.create(
        model=settings.model,
        input="Reply with exactly API_OK.",
        max_output_tokens=settings.max_output_tokens,
    )
    return response.output_text.strip()
