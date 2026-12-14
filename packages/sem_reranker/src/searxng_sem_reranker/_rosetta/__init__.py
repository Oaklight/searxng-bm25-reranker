"""Wire-format converters ported from llm-rosetta (Oaklight/llm-rosetta).

Provenance:
  Source: https://github.com/Oaklight/llm-rosetta
  Docs:   https://llm-rosetta.readthedocs.io

What is borrowed:
  embeddings — openai, cohere, jina, voyage
  rerank     — jina, cohere, voyage
  decisions  — systemone (TypeSafe System One / Jev), openai_decisions (POST /v1/decisions)

Payload shapes follow llm-rosetta converters:
  converters/embeddings/{openai,cohere,jina,voyage}.py
  converters/rerank/{jina,cohere,voyage}.py
  converters/decisions/{systemone,openai}.py
  (catalog: formats/catalog.py)

This package keeps the same behaviour as the previous ``_providers.py`` but
structured to mirror llm-rosetta's per-format converter layout so that
syncing with upstream is a per-file diff.
"""

from __future__ import annotations

from .decisions import DECISION_FORMATS  # noqa: F401
from .embeddings import EMBED_FORMATS, embedding_body, parse_embeddings  # noqa: F401
from .rerank import RERANK_FORMATS, parse_rerank, rerank_body  # noqa: F401

__all__ = [
    "DECISION_FORMATS",
    "EMBED_FORMATS",
    "RERANK_FORMATS",
    "embedding_body",
    "parse_embeddings",
    "parse_rerank",
    "rerank_body",
]
