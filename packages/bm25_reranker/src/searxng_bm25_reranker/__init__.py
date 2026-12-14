"""BM25 reranking plugin for SearXNG.

Uses sparse_search (zerodep BM25 implementation) to rerank search results
by text relevance, with RRF fusion to preserve engine ranking signals.

The scoring library imports without SearXNG.  ``SXNGPlugin`` is loaded lazily
from :mod:`searxng_bm25_reranker._plugin` so importing this package never
requires SearXNG to be installed.

The module also exposes the pure scoring helpers that ``sem_reranker`` uses
when it coordinates a combined BM25 + neural ranking.
"""

from __future__ import annotations

import html as html_lib
import logging
import math
import re
import typing as t
import urllib.parse

from ._positions import rewrite_positions
from ._settings import DEFAULTS, _plugin_settings, _read_setting
from ._settings import _coordinator_setting as _coordinator_setting
from ._settings import _is_coordinator as _is_coordinator
from ._settings import _neural_weight as _neural_weight
from ._tokenizer import cjk_tokenize
from ._vendor.sparse_search import Result as SparseResult
from ._vendor.sparse_search import SparseIndex, rrf

__version__ = "0.4.1"

__all__ = [
    "DEFAULTS",
    "SparseIndex",
    "SparseResult",
    "rrf",
    "rank_by_score",
    "rank_results",
    "rewrite_positions",
    "score_results",
]

logger = logging.getLogger(__name__)

# Only an actual tag: `<x`, `</x`, with quoted attribute values allowed to
# contain `>`. A bare `<` followed by punctuation or space (e.g.
# `a < b and c > d`) must survive untouched.
_TAG_RE = re.compile(r"</?[a-zA-Z](?:[^>\"']|\"[^\"]*\"|'[^']*')*>")


class _Ranked(t.Protocol):
    """Minimal shape shared by sparse_search and semantic_search results."""

    doc_id: str
    score: float


_RankedT = t.TypeVar("_RankedT", bound=_Ranked)


def __getattr__(name: str) -> t.Any:
    if name == "SXNGPlugin":
        from ._plugin import SXNGPlugin

        return SXNGPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def score_results(
    query: str,
    results: list[t.Any],
    config: t.Mapping[str, t.Any] | None = None,
) -> list[float | None]:
    """Return one BM25 score per result, or ``None`` when none is available.

    The index is built for this request only. A result with no title and no
    content is absent from the index. An indexed result that the search does
    not return also scores ``None``; callers that need the engine ranking use
    :func:`_valid_indices` separately.
    """
    cfg = _plugin_settings("bm25_reranker") if config is None else config

    idx = SparseIndex(
        variant="bm25",
        delta=0.0,
        field_weights={
            "title": _read_setting("title_weight", cfg, minimum=0.0),
            "content": _read_setting("content_weight", cfg, minimum=0.0),
            "url": _read_setting("url_weight", cfg, minimum=0.0),
        },
        tokenize=cjk_tokenize,
    )

    valid_indices: list[int] = []
    for i, r in enumerate(results):
        title = _get_text(r, "title")
        content = _get_text(r, "content")
        if not title and not content:
            continue
        idx.add(
            str(i),
            {
                "title": title,
                "content": content,
                "url": _url_text(_get_text(r, "url")),
            },
        )
        valid_indices.append(i)

    scores: list[float | None] = [None] * len(results)

    if len(valid_indices) < 2:
        return scores

    for item in idx.search(query, top_k=len(valid_indices)):
        scores[int(item.doc_id)] = item.score

    return scores


def _valid_indices(results: list[t.Any]) -> list[int]:
    """Return the indices of results with indexable title or content text."""
    valid: list[int] = []
    for i, result in enumerate(results):
        if _get_text(result, "title") or _get_text(result, "content"):
            valid.append(i)
    return valid


def rank_results(
    query: str,
    results: list[t.Any],
    config: t.Mapping[str, t.Any] | None = None,
) -> list[int]:
    """Return result indices sorted by BM25 score, then original order."""
    return rank_by_score(score_results(query, results, config))


def rank_by_score(scores: list[float | None]) -> list[int]:
    """Sort indices by descending score, breaking ties by original index."""
    return sorted(
        (i for i, score in enumerate(scores) if score is not None),
        key=lambda i: (-t.cast(float, scores[i]), i),
    )


def _rewrite_positions(results: list[t.Any], fused: list[SparseResult]) -> None:
    """Compatibility wrapper: rewrite from a fused result list."""
    rewrite_positions(results, [int(f.doc_id) for f in fused])


def _url_text(url: str) -> str:
    """Reduce a URL to host and path for the BM25 ``url`` field.

    Scheme, query, and fragment are dropped. Query strings often carry
    tracking parameters, and the scheme only adds ``http``/``https`` noise.
    Percent escapes are decoded so CJK slugs match the tokenizer.
    """
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return url
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = urllib.parse.unquote(parsed.path)
    return f"{host} {path}".strip()


def _get_text(result: t.Any, field: str) -> str:
    """Extract a text field from an object supporting ``[]`` or attribute access.

    SearXNG hands over raw engine HTML, so tags are dropped and entities
    decoded; otherwise markup noise (div, href, www, com) drowns real terms
    and inflates the term frequency of the ones that matter.
    """
    try:
        val = result[field]
    except (KeyError, IndexError, TypeError):
        val = getattr(result, field, "")
    if not isinstance(val, str):
        return ""
    # Decode entities before stripping. Stripping first lets `&lt;script&gt;`
    # survive the regex and then unescape into a real tag, whose words would be
    # indexed as content -- the noise this function exists to remove.
    val = html_lib.unescape(val)
    return _TAG_RE.sub(" ", val)


def _compile_url_priority(raw: t.Any) -> list[tuple[re.Pattern[str], float]]:
    """Compile ``url_priority`` entries, skipping anything malformed."""
    if not isinstance(raw, t.Mapping):
        return []

    compiled: list[tuple[re.Pattern[str], float]] = []
    for pattern, multiplier in raw.items():
        if not isinstance(pattern, str):
            continue
        if isinstance(multiplier, bool):
            logger.warning("url_priority %r: bool is not a multiplier", pattern)
            continue
        try:
            value = float(multiplier)
        except (TypeError, ValueError):
            logger.warning("url_priority %r: %r is not a number", pattern, multiplier)
            continue
        if math.isnan(value) or value < 0:
            logger.warning(
                "url_priority %r: invalid multiplier %r", pattern, multiplier
            )
            continue
        try:
            compiled.append((re.compile(pattern), value))
        except re.error:
            logger.warning("url_priority %r: invalid regular expression", pattern)
    return compiled


def _apply_url_priority(
    fused: list[_RankedT],
    results: list[t.Any],
    patterns: list[tuple[re.Pattern[str], float]],
) -> list[_RankedT]:
    """Multiply fused scores for URLs matching configured patterns."""
    if not patterns:
        return fused

    for item in fused:
        result = results[int(item.doc_id)]
        try:
            url = result["url"]
        except (KeyError, IndexError, TypeError):
            url = getattr(result, "url", "")
        if not isinstance(url, str):
            continue

        score = item.score
        for pattern, multiplier in patterns:
            if pattern.search(url):
                score *= multiplier
        if not math.isnan(score):
            item.score = score

    return sorted(fused, key=lambda r: (-r.score, int(r.doc_id)))


def _neural_scores(
    query: str,
    results: list[t.Any],
    search: t.Any,
) -> list[float | None] | None:
    """Ask the semantic package for scores when it is active and installed."""
    active = getattr(search, "user_plugins", None)
    if active is not None and "sem_reranker" not in list(active):
        return None

    try:
        from searxng_sem_reranker import score_neural  # ty: ignore[unresolved-import]
    except ImportError:
        return None

    try:
        return score_neural(query, results)
    except Exception:
        logger.exception("Semantic scoring failed, continuing with BM25 only")
        return None
