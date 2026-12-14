"""SearXNG plugin class.

Kept separate from ``__init__`` so the scoring library can be imported without
SearXNG.  The package exposes ``SXNGPlugin`` lazily through ``__getattr__``.
"""

from __future__ import annotations

import logging
import typing as t

import searxng_bm25_reranker as bm25
from searx import settings  # ty: ignore[unresolved-import]
from searx.plugins import Plugin, PluginInfo  # ty: ignore[unresolved-import]

from ._gate import load_gate, should_escalate
from ._positions import rewrite_positions
from ._settings import _is_coordinator, _neural_weight, _plugin_settings, _read_setting

if t.TYPE_CHECKING:
    from searx.extended_types import SXNG_Request  # ty: ignore[unresolved-import]
    from searx.plugins import PluginCfg  # ty: ignore[unresolved-import]
    from searx.search import SearchWithPlugins  # ty: ignore[unresolved-import]

logger = logging.getLogger(__name__)


class SXNGPlugin(Plugin):
    """Rerank search results using BM25 scoring with RRF fusion."""

    id = "bm25_reranker"

    def __init__(self, plg_cfg: PluginCfg) -> None:
        super().__init__(plg_cfg)
        self._url_priority = bm25._compile_url_priority(
            _plugin_settings(self.id).get("url_priority")
        )
        self.info = PluginInfo(
            id=self.id,
            name="BM25 Reranker",
            description="Reranks search results using BM25 text relevance scoring with RRF fusion.",
            preference_section="general",
        )

    def _setting(
        self, name: str, *, integer: bool = False, minimum: float = 1.0
    ) -> float:
        """Read an optional numeric setting, falling back to the default.

        Tunables live in a top-level ``bm25_reranker:`` block in settings.yml,
        not under ``plugins:`` -- that mapping only carries ``active``, and
        ``PluginCfg`` is a dataclass that rejects unknown keys (see
        :func:`_plugin_settings`). A bad value must not take the reranker down.
        """
        return _read_setting(
            name, _plugin_settings(self.id), integer=integer, minimum=minimum
        )

    def post_search(self, request: SXNG_Request, search: SearchWithPlugins) -> None:
        """Rerank results by BM25 relevance fused with original engine ranking.

        Every touch of the SearXNG API stays inside the try block: a SearXNG
        upgrade must degrade to "original order", never break the search.
        """
        try:
            if not _is_coordinator(search, self.id):
                return None

            results_map = search.result_container.main_results_map
            if len(results_map) < 2:
                return None

            query = search.search_query.query
            if not query or not query.strip():
                return None

            self._rerank(query, results_map, search)
            logger.debug(
                "BM25 reranker processed %d results for: %s",
                len(results_map),
                query[:50],
            )
        except Exception:
            logger.exception("BM25 reranking failed, keeping original order")

        return None

    def _rerank(
        self,
        query: str,
        results_map: dict[str, t.Any],
        search: SearchWithPlugins | None = None,
    ) -> None:
        """Core reranking logic.

        Args:
            query: Original search query.
            results_map: Dict of result hash -> MainResult/LegacyResult objects.
            search: Per-request SearXNG object, used only to detect sem_reranker.
        """
        results = list(results_map.values())
        valid_indices = bm25._valid_indices(results)

        if len(valid_indices) < 2:
            return

        scores = bm25.score_results(query, results)

        # Engine ranking mirrors the original insertion (engine) order.
        engine_ranking = [
            bm25.SparseResult(doc_id=str(i), score=1.0 / (rank + 1))
            for rank, i in enumerate(valid_indices)
        ]

        bm25_ranking = [
            bm25.SparseResult(doc_id=str(i), score=t.cast(float, scores[i]))
            for i in bm25.rank_by_score(scores)
        ]

        lists = [engine_ranking, bm25_ranking]
        weights = [
            self._setting("engine_weight", minimum=0.0),
            self._setting("bm25_weight", minimum=0.0),
        ]

        gate = load_gate(settings)
        docs = (
            []
            if not gate.enabled
            else [
                bm25._get_text(r, "title") + "\n" + bm25._get_text(r, "content")
                for r in results
            ]
        )
        escalate, reason = should_escalate(query, docs, scores, valid_indices, gate)
        if escalate:
            logger.info("BM25 escalation gate open: %s", reason)
        else:
            logger.debug("BM25 escalation gate closed: %s", reason)

        neural_scores = (
            bm25._neural_scores(query, results, search) if escalate else None
        )
        if neural_scores is not None and any(
            score is not None for score in neural_scores
        ):
            neural_ranking = [
                bm25.SparseResult(doc_id=str(i), score=t.cast(float, neural_scores[i]))
                for i in bm25.rank_by_score(neural_scores)
            ]
            lists.append(neural_ranking)
            weights.append(_neural_weight())

        fused = bm25.rrf(
            *lists,
            k=int(self._setting("rrf_k", integer=True)),
            weights=weights,
        )

        # RRF sorts by score only; ties fall back to insertion order. Sort by
        # original index instead so the result is deterministic.
        fused.sort(key=lambda r: (-r.score, int(r.doc_id)))

        # Multiply fused scores for URLs matching a configured pattern
        fused = bm25._apply_url_priority(fused, results, self._url_priority)

        rewrite_positions(results, [int(item.doc_id) for item in fused])

        logger.debug("BM25 reranked %d results for query: %s", len(fused), query[:50])
