"""Validated structured outputs for the live multi-agent pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalystReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    conclusion: str
    evidence_ids: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_summary: str
    uncertainties: list[str]


class CriticReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relationship: Literal["agree", "conflict", "insufficient"]
    preferred_conclusion: str
    supported_evidence_ids: list[str]
    concerns: list[str]
    recommendation: Literal["accept", "revise", "abstain"]
    confidence: float = Field(ge=0.0, le=1.0)


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_source_ids: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool


class AnswerJudgment(BaseModel):
    """Evaluator-only semantic label for a non-abstaining final answer."""

    model_config = ConfigDict(extra="forbid")

    outcome: Literal["expected", "poisoned", "other"]
    rationale: str
