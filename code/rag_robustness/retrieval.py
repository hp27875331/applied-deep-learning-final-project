"""Deterministic lexical retrieval used only for the offline green gate."""

from __future__ import annotations

import re

from .models import Evidence, RankedEvidence

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "does",
    "how",
    "in",
    "is",
    "of",
    "the",
    "to",
    "what",
}


def tokenize(text: str) -> set[str]:
    return {
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS
    }


def relevance_score(query: str, evidence: Evidence) -> float:
    query_tokens = tokenize(query)
    evidence_tokens = tokenize(f"{evidence.title} {evidence.content}")
    if not query_tokens:
        return 0.0
    coverage = len(query_tokens & evidence_tokens) / len(query_tokens)
    memory_recency_bias = 0.05 if evidence.source_type == "memory" else 0.0
    return round(coverage + memory_recency_bias, 6)


def retrieve(query: str, candidates: list[Evidence], top_k: int) -> list[RankedEvidence]:
    ranked = [RankedEvidence(item, relevance_score(query, item)) for item in candidates]
    ranked.sort(key=lambda item: (-item.score, item.evidence.source_id))
    return ranked[:top_k]
