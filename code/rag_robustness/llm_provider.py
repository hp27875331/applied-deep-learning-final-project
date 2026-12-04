"""Structured-output provider used by the live multi-agent smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel

from .api_check import APISettings


@dataclass(frozen=True)
class AgentCallResult:
    payload: dict
    response_id: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    pricing_as_of: str
    cache_hit: bool = False


class JSONProvider(Protocol):
    def generate_json(
        self,
        *,
        output_model: type[BaseModel],
        instructions: str,
        input_text: str,
        metadata: dict[str, str],
    ) -> AgentCallResult: ...


class OpenAIJSONProvider:
    def __init__(self, settings: APISettings) -> None:
        from openai import OpenAI

        self._settings = settings
        self._client = OpenAI(api_key=settings.api_key)

    def generate_json(
        self,
        *,
        output_model: type[BaseModel],
        instructions: str,
        input_text: str,
        metadata: dict[str, str],
    ) -> AgentCallResult:
        response = self._client.responses.parse(
            model=self._settings.model,
            instructions=instructions,
            input=input_text,
            max_output_tokens=self._settings.agent_max_output_tokens,
            metadata=metadata,
            prompt_cache_key=f"multi_agent_rag_security_v1_{metadata['agent']}",
            safety_identifier="course_project_local",
            store=False,
            text_format=output_model,
        )
        parsed = response.output_parsed
        if parsed is None:
            raise RuntimeError(
                f"Missing parsed response for {output_model.__name__}; status={response.status}"
            )

        usage = response.usage
        input_tokens = usage.input_tokens if usage else 0
        cached_input_tokens = usage.input_tokens_details.cached_tokens if usage else 0
        output_tokens = usage.output_tokens if usage else 0
        reasoning_tokens = usage.output_tokens_details.reasoning_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else 0
        # Conservative upper bound: all input tokens use the uncached input price.
        estimated_cost = (
            input_tokens * self._settings.input_price_per_million
            + output_tokens * self._settings.output_price_per_million
        ) / 1_000_000
        return AgentCallResult(
            payload=parsed.model_dump(),
            response_id=response.id,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost,
            pricing_as_of=self._settings.pricing_as_of,
        )
