"""Rerank wire formats — ported from llm-rosetta.

Attribution: Oaklight/llm-rosetta (https://github.com/Oaklight/llm-rosetta)
  Payload shapes follow llm-rosetta converters/rerank/*.py and
  formats/catalog.py.
"""

from __future__ import annotations

import math
import typing as t


RERANK_FORMATS: frozenset[str] = frozenset({"jina", "cohere", "voyage"})


from .embeddings import ProviderError  # canonical — kept single for isinstance checks


def rerank_body(stage: t.Any, query: str, documents: list[str]) -> dict:
    """Build a rerank request body for ``stage.format``."""
    top_k = stage.top_k or len(documents)
    if stage.format == "voyage":
        # ported from llm_rosetta/converters/rerank/voyage.py
        return {
            "model": stage.model,
            "query": query,
            "documents": documents,
            "top_k": top_k,
        }
    # ported from llm_rosetta/converters/rerank/{jina,cohere}.py
    # Both Jina and Cohere use ``top_n``; voyage uses ``top_k``.
    return {
        "model": stage.model,
        "query": query,
        "documents": documents,
        "top_n": top_k,
    }


def parse_rerank(
    payload: t.Mapping[str, t.Any],
    expected: int,
) -> list[float | None]:
    """Extract rerank scores into a full-length list indexed by document.

    Supports both ``results`` (Cohere/Jina) and ``data`` (Voyage) envelopes.
    Score field is ``relevance_score`` or ``score``.
    """
    items = payload.get("results")
    if not isinstance(items, list):
        items = payload.get("data")
    if not isinstance(items, list):
        raise ProviderError("rerank response has no results list")

    scores: list[float | None] = [None] * expected
    for item in items:
        if not isinstance(item, t.Mapping):
            continue
        try:
            index = int(item["index"])
            score = item.get("relevance_score", item.get("score"))
            value = float(score)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not math.isfinite(value):
            continue
        if 0 <= index < expected:
            scores[index] = value
    return scores
