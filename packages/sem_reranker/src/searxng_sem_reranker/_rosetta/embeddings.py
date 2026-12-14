"""Embedding wire formats — ported from llm-rosetta.

Attribution: Oaklight/llm-rosetta (https://github.com/Oaklight/llm-rosetta)
  Payload shapes follow llm-rosetta converters/embeddings/*.py and
  formats/catalog.py.
  Per-format references are noted inline.
"""

from __future__ import annotations

import math
import typing as t


EMBED_FORMATS: frozenset[str] = frozenset({"openai", "cohere", "jina", "voyage"})

# ---------------------------------------------------------------------------
# Request builders  (ported from llm-rosetta converters/embeddings/*.py)
# ---------------------------------------------------------------------------


def embedding_body(stage: t.Any, texts: list[str], query: bool) -> dict:
    """Build an embedding request body for ``stage.format``."""
    fmt = stage.format
    if fmt == "openai":
        # ported from llm_rosetta/converters/embeddings/openai.py
        return {
            "model": stage.model,
            "input": texts,
            "encoding_format": "float",
        }
    if fmt == "cohere":
        # ported from llm_rosetta/converters/embeddings/cohere.py
        return {
            "model": stage.model,
            "texts": texts,
            "input_type": "search_query" if query else "search_document",
            "embedding_types": ["float"],
        }
    if fmt == "jina":
        # ported from llm_rosetta/converters/embeddings/jina.py
        return {
            "model": stage.model,
            "input": texts,
            "task": "retrieval.query" if query else "retrieval.passage",
        }
    # ported from llm_rosetta/converters/embeddings/voyage.py
    # also listed in formats/catalog.py as EMBED_FORMATS
    return {
        "model": stage.model,
        "input": texts,
        "input_type": "query" if query else "document",
    }


# ---------------------------------------------------------------------------
# Response parsers
# ---------------------------------------------------------------------------


class ProviderError(Exception):
    """A provider request failed; the caller keeps the previous ranking."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def parse_embeddings(
    fmt: str,
    payload: t.Mapping[str, t.Any],
    expected: int,
) -> list[list[float]]:
    """Extract vectors from an embedding response and preserve input order."""
    vectors = _vectors_from_payload(fmt, payload)
    if len(vectors) != expected:
        raise ProviderError(
            f"embedding response has {len(vectors)} vectors, expected {expected}"
        )
    return [_parse_vector(vector) for vector in vectors]


def _vectors_from_payload(
    fmt: str,
    payload: t.Mapping[str, t.Any],
) -> list[t.Any]:
    """Locate the raw vector list in any supported response shape."""
    if fmt == "cohere":
        # cohere: {embeddings: {float: [...]}} or {embeddings: [...]}
        # ported from llm_rosetta/converters/embeddings/cohere.py
        embeddings = payload.get("embeddings")
        if isinstance(embeddings, t.Mapping):
            embeddings = embeddings.get("float")
        vectors = embeddings
    else:
        # openai/jina/voyage: {data: [{index, embedding}, ...]}
        # ported from llm_rosetta/converters/embeddings/openai.py
        items = payload.get("data")
        if not isinstance(items, list):
            raise ProviderError("embedding response has no data list")
        if all(isinstance(item, t.Mapping) and "index" in item for item in items):
            try:
                items = sorted(items, key=lambda item: int(item["index"]))
            except (TypeError, ValueError) as exc:
                raise ProviderError("embedding response has a malformed index") from exc
        vectors = [
            item.get("embedding") if isinstance(item, t.Mapping) else None
            for item in items
        ]

    if not isinstance(vectors, list):
        raise ProviderError("embedding response has no vector list")
    return vectors


def _parse_vector(vector: t.Any) -> list[float]:
    """Convert one raw vector to floats, rejecting NaN and infinity."""
    if not isinstance(vector, list) or not vector:
        raise ProviderError("embedding response contains a malformed vector")
    numbers: list[float] = []
    for value in t.cast(list[t.Any], vector):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProviderError(
                "embedding response contains a non-numeric value"
            ) from exc
        if not math.isfinite(number):
            raise ProviderError("embedding response contains a non-finite value")
        numbers.append(number)
    return numbers
