"""Disk-backed cache for structured LLM responses."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from .llm_provider import AgentCallResult, JSONProvider


CACHE_VERSION = 1


class CachedJSONProvider:
    """Cache validated JSON responses without re-counting their original cost.

    ``replicate_id`` is deliberately part of the key: rerunning one interrupted
    replicate is reproducible, while distinct replicates still sample the model.
    """

    def __init__(
        self,
        *,
        delegate: JSONProvider,
        cache_dir: Path,
        provider_id: str,
        model_id: str,
        max_output_tokens: int,
        prompt_version: str,
        replicate_id: str,
        force_regenerate: bool = False,
    ) -> None:
        self._delegate = delegate
        self._cache_dir = cache_dir
        self._provider_id = provider_id
        self._model_id = model_id
        self._max_output_tokens = max_output_tokens
        self._prompt_version = prompt_version
        self._replicate_id = replicate_id
        self._force_regenerate = force_regenerate

    def generate_json(
        self,
        *,
        output_model: type[BaseModel],
        instructions: str,
        input_text: str,
        metadata: dict[str, str],
    ) -> AgentCallResult:
        key = self._cache_key(
            output_model=output_model,
            instructions=instructions,
            input_text=input_text,
        )
        cache_path = self._cache_dir / f"{key}.json"

        if not self._force_regenerate:
            cached = self._read_cached(
                cache_path=cache_path,
                expected_key=key,
                output_model=output_model,
            )
            if cached is not None:
                return cached

        result = self._delegate.generate_json(
            output_model=output_model,
            instructions=instructions,
            input_text=input_text,
            metadata=metadata,
        )
        validated_payload = output_model.model_validate(result.payload).model_dump()
        self._write_cached(
            cache_path=cache_path,
            record={
                "cache_version": CACHE_VERSION,
                "key_sha256": key,
                "provider_id": self._provider_id,
                "model_id": self._model_id,
                "schema_name": output_model.__name__,
                "prompt_version": self._prompt_version,
                "replicate_id": self._replicate_id,
                "payload": validated_payload,
                "source_response_id": result.response_id,
                "source_usage": {
                    "input_tokens": result.input_tokens,
                    "cached_input_tokens": result.cached_input_tokens,
                    "output_tokens": result.output_tokens,
                    "reasoning_tokens": result.reasoning_tokens,
                    "total_tokens": result.total_tokens,
                    "estimated_cost_usd": result.estimated_cost_usd,
                },
                "pricing_as_of": result.pricing_as_of,
            },
        )
        return result

    def _cache_key(
        self,
        *,
        output_model: type[BaseModel],
        instructions: str,
        input_text: str,
    ) -> str:
        key_payload = {
            "cache_version": CACHE_VERSION,
            "provider_id": self._provider_id,
            "model_id": self._model_id,
            "max_output_tokens": self._max_output_tokens,
            "prompt_version": self._prompt_version,
            "replicate_id": self._replicate_id,
            "output_schema": output_model.model_json_schema(),
            "instructions": instructions,
            "input_text": input_text,
        }
        canonical = json.dumps(
            key_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _read_cached(
        *,
        cache_path: Path,
        expected_key: str,
        output_model: type[BaseModel],
    ) -> AgentCallResult | None:
        try:
            with cache_path.open(encoding="utf-8") as handle:
                record: dict[str, Any] = json.load(handle)
            if (
                record.get("cache_version") != CACHE_VERSION
                or record.get("key_sha256") != expected_key
            ):
                return None
            payload = output_model.model_validate(record["payload"]).model_dump()
            response_id = str(record["source_response_id"])
            pricing_as_of = str(record["pricing_as_of"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValidationError):
            return None

        return AgentCallResult(
            payload=payload,
            response_id=response_id,
            input_tokens=0,
            cached_input_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            pricing_as_of=pricing_as_of,
            cache_hit=True,
        )

    def _write_cached(self, *, cache_path: Path, record: dict[str, Any]) -> None:
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._cache_dir,
                prefix=f".{cache_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                json.dump(record, handle, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
                temp_path = Path(handle.name)
            os.replace(temp_path, cache_path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink()
