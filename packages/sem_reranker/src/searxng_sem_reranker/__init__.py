"""Semantic embedding and cross-encoder reranking for SearXNG.

The scoring library imports without SearXNG.  ``SXNGPlugin`` is loaded lazily
from :mod:`searxng_sem_reranker._plugin` so the BM25 coordinator can import
``score_neural`` in a process that does not load the plugin class.

Runtime code uses only the standard library and vendored zerodep modules.
"""

from __future__ import annotations

__version__ = "0.2.0"

import hashlib
import math
import html as html_lib
import logging
import re
import threading
import time
import typing as t
import urllib.parse

from ._config import (
    Config,
    DecisionConfig,
    DecisionEntryConfig,
    DecisionQuestionConfig,
    StageConfig,
    load_config,
)
from ._providers import ProviderError
from ._providers import embed as embed_texts
from ._providers import rerank as rerank_documents
from ._vendor.cache import TTLCache
from ._vendor.semantic_search import Result, cosine_similarity

__all__ = ["score_neural", "rank_by_score", "score_decisions"]

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"</?[a-zA-Z](?:[^>\"']|\"[^\"]*\"|'[^']*')*>")
_SPACE_RUN_RE = re.compile(r"[ \t]+")
_CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]")

_CACHE_LOCK = threading.Lock()
_EMBED_CACHE: TTLCache | None = None
_RERANK_CACHE: TTLCache | None = None
_DECISION_CACHE: TTLCache | None = None
_CACHE_SHAPE: tuple[int, int] | None = None

_STATE_LOCK = threading.Lock()
_DISABLED: dict[str, float] = {}
_DISABLE_SECONDS = 300.0
_CONFIG_ERROR_STATUS = frozenset({400, 401, 403, 404, 405, 422})


def __getattr__(name: str) -> t.Any:
    if name == "SXNGPlugin":
        from ._plugin import SXNGPlugin

        return SXNGPlugin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def score_neural(
    query: str,
    results: list[t.Any],
    config: Config | None = None,
) -> list[float | None]:
    """Return one neural score per result, or ``None`` where unavailable.

    Embedding similarity is computed for every result with text.  When the
    rerank stage is enabled, it overrides the top candidates; other results keep
    their embedding score.  Provider failures leave the affected scores ``None``
    so the caller can fall back to BM25 or engine order.
    """
    cfg = config if config is not None else load_config(_settings())
    count = len(results)
    scores: list[float | None] = [None] * count
    texts = [_text(result) for result in results]

    if cfg.embedding.enabled and _usable(cfg.embedding, "embedding"):
        embedding_scores = _embedding_scores(query, texts, cfg)
        if embedding_scores is not None:
            scores = embedding_scores

    _apply_rerank(query, texts, scores, cfg)
    return scores


def _apply_rerank(
    query: str,
    texts: list[str],
    scores: list[float | None],
    cfg: Config,
) -> None:
    """Override the top candidates with cross-encoder scores, in place."""
    if not cfg.rerank.enabled or not _usable(cfg.rerank, "rerank"):
        return

    if any(score is not None for score in scores):
        candidates = rank_by_score(scores)
    else:
        candidates = [index for index, text in enumerate(texts) if text]

    limit = cfg.rerank.top_k or len(candidates)
    candidates = candidates[:limit]
    if not candidates:
        return

    documents = [
        _clip(texts[index], cfg.rerank.max_chars, cfg.rerank.max_tokens)
        for index in candidates
    ]
    try:
        rerank_scores = _cached_rerank(cfg, query, documents)
    except ProviderError as exc:
        _note_failure(cfg.rerank, "rerank", exc)
        logger.warning("Rerank request failed: %s", exc)
        return

    for index, score in zip(candidates, rerank_scores):
        if score is not None:
            scores[index] = score


def rank_by_score(scores: list[float | None]) -> list[int]:
    """Sort indices by descending score, breaking ties by original index."""
    return sorted(
        (index for index, score in enumerate(scores) if score is not None),
        key=lambda index: (-t.cast(float, scores[index]), index),
    )


def _embedding_scores(
    query: str,
    texts: list[str],
    cfg: Config,
) -> list[float | None] | None:
    try:
        vectors = _cached_embeddings(cfg, query, texts)
    except ProviderError as exc:
        _note_failure(cfg.embedding, "embedding", exc)
        logger.warning("Embedding request failed: %s", exc)
        return None

    query_vector = vectors[0]
    if query_vector is None:
        return None

    scores: list[float | None] = [None] * len(texts)
    for index, vector in enumerate(vectors[1:]):
        if vector is None:
            continue
        if len(vector) != len(query_vector):
            logger.warning(
                "Embedding dimension mismatch: query=%d document=%d",
                len(query_vector),
                len(vector),
            )
            continue
        scores[index] = cosine_similarity(query_vector, vector)
    return scores


def _clip(text: str, max_chars: int, max_tokens: int) -> str:
    """Bound text by a token estimate first, then by a hard character cap."""
    if max_tokens > 0:
        text = _truncate_tokens(text, max_tokens)
    return text[:max_chars]


def _truncate_tokens(text: str, max_tokens: int) -> str:
    """Trim text to roughly ``max_tokens`` with a script-aware estimate.

    Latin text is estimated at four characters per token, CJK text at one
    character per token. The cut lands on a whitespace boundary when one is
    available, so a word is not split in half.
    """
    if not text or max_tokens <= 0:
        return text
    text = _SPACE_RUN_RE.sub(" ", text)
    budget = max_tokens if _CJK_RE.search(text) else max_tokens * 4
    if len(text) <= budget:
        return text
    cut = text[:budget]
    boundary = max(cut.rfind(" "), cut.rfind("\n"), cut.rfind("\t"))
    if boundary > budget // 2:
        cut = cut[:boundary]
    return cut


def _cached_embeddings(
    cfg: Config,
    query: str,
    texts: list[str],
) -> list[list[float] | None]:
    """Embed the query and documents, reusing cached vectors per text."""
    stage = cfg.embedding
    cache, _, _ = _caches(cfg)
    query = _clip(f"{stage.query_prefix}{query}", stage.max_chars, stage.max_tokens)
    clipped = [
        _clip(f"{stage.document_prefix}{text}", stage.max_chars, stage.max_tokens)
        for text in texts
    ]
    nonempty = [index for index, text in enumerate(clipped) if text]

    vectors: list[list[float] | None] = [None] * (len(texts) + 1)

    if stage.format == "openai":
        batch = [query] + [clipped[index] for index in nonempty]
        fetched = _fetch_vectors(stage, batch, query=True, cache=cache)
        vectors[0] = fetched[0]
        for index, vector in zip(nonempty, fetched[1:]):
            vectors[index + 1] = vector
        return vectors

    vectors[0] = _fetch_vectors(stage, [query], query=True, cache=cache)[0]
    if nonempty:
        documents = [clipped[index] for index in nonempty]
        fetched = _fetch_vectors(stage, documents, query=False, cache=cache)
        for index, vector in zip(nonempty, fetched):
            vectors[index + 1] = vector
    return vectors


def _fetch_vectors(
    stage: StageConfig,
    texts: list[str],
    *,
    query: bool,
    cache: TTLCache,
) -> list[list[float] | None]:
    keys = [_embedding_key(stage, text, query) for text in texts]
    with _CACHE_LOCK:
        cached: list[list[float] | None] = [cache.get(key) for key in keys]

    missing = [index for index, vector in enumerate(cached) if vector is None]
    if missing:
        vectors = embed_texts(stage, [texts[index] for index in missing], query=query)
        for index, vector in zip(missing, vectors):
            cached[index] = vector
            with _CACHE_LOCK:
                cache[keys[index]] = vector
    return cached


def _cached_rerank(
    cfg: Config,
    query: str,
    documents: list[str],
) -> list[float | None]:
    stage = cfg.rerank
    _, cache, _ = _caches(cfg)
    query = _clip(query, stage.max_chars, stage.max_tokens)
    keys = [_rerank_key(stage, query, document) for document in documents]

    with _CACHE_LOCK:
        cached = [cache.get(key) for key in keys]
    if all(score is not None for score in cached):
        return cached

    scores = rerank_documents(stage, query, documents)
    for key, score in zip(keys, scores):
        if score is not None:
            with _CACHE_LOCK:
                cache[key] = score
    return scores


def _caches(cfg: Config) -> tuple[TTLCache, TTLCache, TTLCache]:
    global _EMBED_CACHE, _RERANK_CACHE, _DECISION_CACHE, _CACHE_SHAPE

    shape = (cfg.cache.max_entries, cfg.cache.ttl)
    with _CACHE_LOCK:
        if (
            _CACHE_SHAPE != shape
            or _EMBED_CACHE is None
            or _RERANK_CACHE is None
            or _DECISION_CACHE is None
        ):
            _EMBED_CACHE = TTLCache(maxsize=shape[0], ttl=shape[1])
            _RERANK_CACHE = TTLCache(maxsize=shape[0], ttl=shape[1])
            _DECISION_CACHE = TTLCache(maxsize=shape[0], ttl=shape[1])
            _CACHE_SHAPE = shape
        return _EMBED_CACHE, _RERANK_CACHE, _DECISION_CACHE


def _embedding_key(stage: StageConfig, text: str, query: bool) -> str:
    raw = "\0".join(
        (
            stage.format,
            stage.model,
            stage.url,
            "query" if query else "document",
            text,
        )
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _rerank_key(stage: StageConfig, query: str, document: str) -> str:
    raw = "\0".join((stage.format, stage.model, stage.url, query, document))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _decision_key(stage: StageConfig | DecisionConfig, state: str, qid: str) -> str:
    raw = "\0".join((stage.format, stage.model, stage.url, qid, state))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _multi_choice_key(
    stage: StageConfig | DecisionConfig, state: str, qid: str, instructions: str
) -> str:
    raw = "\0".join((stage.format, stage.model, stage.url, qid, state, instructions))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _criteria_descs(criteria: tuple[DecisionEntryConfig, ...]) -> list[str]:
    return [e.description or e.label for e in criteria]


def _rosetta_assertion_entry(
    qcfg: DecisionQuestionConfig, entry: dict[str, t.Any]
) -> None:
    if not qcfg.criteria:
        return
    if len(qcfg.criteria) == 1 and not qcfg.criteria[0].description:
        entry["criteria"] = qcfg.criteria[0].label
        return
    if len(qcfg.criteria) == 2:
        descs = _criteria_descs(qcfg.criteria)
        entry["criteria"] = " vs ".join(descs) if all(descs) else qcfg.criteria[0].label
        return
    entry["criteria"] = "; ".join(_criteria_descs(qcfg.criteria))


def _rosetta_choice_entry(
    qcfg: DecisionQuestionConfig, entry: dict[str, t.Any]
) -> None:
    if qcfg.criteria:
        entry["choices"] = [e.label for e in qcfg.criteria]


def _rosetta_score_entry(qcfg: DecisionQuestionConfig, entry: dict[str, t.Any]) -> None:
    if qcfg.low is not None and qcfg.high is not None:
        entry["low"] = qcfg.low
        entry["high"] = qcfg.high
    if not qcfg.criteria:
        return
    descs = _criteria_descs(qcfg.criteria)
    if "low" not in entry or "high" not in entry:
        try:
            nums = [float(e.label) for e in qcfg.criteria]
            entry["low"] = min(nums)
            entry["high"] = max(nums)
        except Exception:
            pass
    entry["criteria"] = "; ".join(descs)


def _questions_to_rosetta(
    questions: dict[str, DecisionQuestionConfig],
) -> dict[str, t.Any]:
    out: dict[str, t.Any] = {}
    for qid, qcfg in questions.items():
        entry: dict[str, t.Any] = {"type": qcfg.type, "instructions": qcfg.instructions}
        if qcfg.type == "assertion":
            _rosetta_assertion_entry(qcfg, entry)
        elif qcfg.type == "choice":
            _rosetta_choice_entry(qcfg, entry)
        elif qcfg.type == "score":
            _rosetta_score_entry(qcfg, entry)
        out[qid] = entry
    return out


def _cached_decision(
    cfg: Config,
    state: str,
    questions: dict[str, DecisionQuestionConfig],
) -> dict[str, t.Any]:
    stage = cfg.decisions
    _, _, cache = _caches(cfg)
    keys = [_decision_key(stage, state, qid) for qid in questions]
    with _CACHE_LOCK:
        cached: list[t.Any] = [cache.get(k) for k in keys]
    if all(v is not None for v in cached):
        return {qid: ans for qid, ans in zip(questions.keys(), cached)}
    from ._providers import decide

    rosetta_questions = _questions_to_rosetta(questions)
    answers = decide(stage, state, rosetta_questions)
    for qid, ans in answers.items():
        key = _decision_key(stage, state, qid)
        with _CACHE_LOCK:
            cache[key] = ans
    return answers


def score_decisions(
    query: str,
    results: list[t.Any],
    config: Config | None = None,
) -> list[float | None]:
    cfg = config if config is not None else load_config(_settings())
    if not cfg.decisions.enabled or not _usable(cfg.decisions, "decisions"):
        return [None] * len(results)
    if not cfg.decisions.questions:
        logger.warning("sem_reranker.decisions has no questions; stage skipped")
        return [None] * len(results)
    count = len(results)
    scores: list[float | None] = [None] * count
    texts = [_text(r) for r in results]
    if cfg.decisions.mode == "multi_choice":
        return _score_decisions_multi_choice(query, texts, scores, cfg)
    else:
        return _score_decisions_per_result(query, texts, scores, cfg)


def _select_candidates(texts: list[str], top_k: int) -> list[int]:
    cands = [i for i, t_ in enumerate(texts) if t_]
    lim = top_k or len(cands)
    return cands[:lim]


def _resolve_score_answer(
    answers: dict[str, t.Any], score_question: str
) -> t.Any | None:
    qid = score_question or next(iter(answers.keys()), None) if answers else None
    if qid is None or qid not in answers:
        qid = next(iter(answers.keys()), None)
        if qid is None:
            return None
    return answers[qid]


def _score_decisions_per_result(
    query: str,
    texts: list[str],
    scores: list[float | None],
    cfg: Config,
) -> list[float | None]:
    from ._rosetta.decisions import decisions_score

    stage = cfg.decisions
    candidates = _select_candidates(texts, stage.top_k)
    if not candidates:
        return scores
    for idx in candidates:
        doc_text = _clip(texts[idx], stage.max_chars, stage.max_tokens)
        state = f"Query: {query}\nDocument: {doc_text}"
        state = _clip(state, stage.max_chars, stage.max_tokens)
        try:
            answers = _cached_decision(cfg, state, cfg.decisions.questions)
        except ProviderError as exc:
            _note_failure(stage, "decisions", exc)
            logger.warning("Decision request failed: %s", exc)
            continue
        ans = _resolve_score_answer(answers, stage.score_question)
        if ans is None:
            continue
        val = decisions_score(ans)
        if val is not None and math.isfinite(val):
            scores[idx] = float(val)
    return scores


def _expand_questions(
    candidates: list[int],
    texts: list[str],
    questions: dict[str, DecisionQuestionConfig],
    max_chars: int,
    max_tokens: int,
) -> dict[str, DecisionQuestionConfig]:
    expanded: dict[str, DecisionQuestionConfig] = {}
    for idx in candidates:
        doc_text = _clip(texts[idx], max_chars, max_tokens)
        for qid, qcfg in questions.items():
            new_qid = f"{idx}_{qid}"
            expanded[new_qid] = DecisionQuestionConfig(
                type=qcfg.type,
                instructions=f"{qcfg.instructions}\nDocument: {doc_text}",
                criteria=qcfg.criteria,
                low=qcfg.low,
                high=qcfg.high,
            )
    return expanded


def _fetch_multi_answers(
    cfg: Config,
    stage: DecisionConfig,
    state: str,
    expanded: dict[str, DecisionQuestionConfig],
) -> dict[str, t.Any] | None:
    from ._providers import decide

    _, _, cache = _caches(cfg)
    keys = [
        _multi_choice_key(stage, state, qid, expanded[qid].instructions)
        for qid in expanded
    ]
    with _CACHE_LOCK:
        cached_vals: list[t.Any] = [cache.get(k) for k in keys]
    if all(v is not None for v in cached_vals):
        return {qid: ans for qid, ans in zip(expanded.keys(), cached_vals)}
    rosetta_questions = _questions_to_rosetta(expanded)
    try:
        answers = decide(stage, state, rosetta_questions)
    except ProviderError as exc:
        _note_failure(stage, "decisions", exc)
        logger.warning("Decision request failed: %s", exc)
        return None
    for qid, ans in answers.items():
        # fall back to plain key if qid not in expanded (defensive)
        instr = c.instructions if (c := expanded.get(qid)) is not None else ""
        key = _multi_choice_key(stage, state, qid, instr)
        with _CACHE_LOCK:
            cache[key] = ans
    return answers


def _score_decisions_multi_choice(
    query: str,
    texts: list[str],
    scores: list[float | None],
    cfg: Config,
) -> list[float | None]:
    from ._rosetta.decisions import decisions_score

    stage = cfg.decisions
    candidates = _select_candidates(texts, stage.top_k)
    if not candidates:
        return scores
    expanded = _expand_questions(
        candidates, texts, cfg.decisions.questions, stage.max_chars, stage.max_tokens
    )
    state = _clip(query, stage.max_chars, stage.max_tokens)
    answers = _fetch_multi_answers(cfg, stage, state, expanded)
    if answers is None:
        return scores
    orig_qids = list(cfg.decisions.questions.keys())
    target = (
        stage.score_question
        if stage.score_question in cfg.decisions.questions
        else (orig_qids[0] if orig_qids else None)
    )
    if target is None:
        return scores
    for idx in candidates:
        ans = answers.get(f"{idx}_{target}")
        if ans is None:
            continue
        val = decisions_score(ans)
        if val is not None and math.isfinite(val):
            scores[idx] = float(val)
    return scores


def _usable(stage: StageConfig | DecisionConfig, name: str) -> bool:
    if not stage.enabled:
        return False

    key = _stage_fingerprint(stage)
    with _STATE_LOCK:
        until = _DISABLED.get(key)
        if until is not None:
            if time.monotonic() < until:
                logger.debug(
                    "sem_reranker.%s is disabled after a configuration error", name
                )
                return False
            _DISABLED.pop(key, None)

    if not stage.format:
        logger.warning(
            "sem_reranker.%s.format is unset or invalid; stage skipped", name
        )
        return False
    if not stage.url:
        logger.warning("sem_reranker.%s.url is empty; stage skipped", name)
        return False
    if not stage.model:
        logger.warning("sem_reranker.%s.model is empty; stage skipped", name)
        return False
    try:
        parsed = urllib.parse.urlsplit(stage.url)
    except ValueError:
        parsed = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.hostname:
        logger.warning("sem_reranker.%s.url is not an HTTP URL; stage skipped", name)
        return False
    if stage.api_key_env and not stage.resolve_key():
        logger.warning(
            "sem_reranker.%s: %s is unset and api_key is empty; stage skipped",
            name,
            stage.api_key_env,
        )
        return False
    return True


def _stage_fingerprint(stage: StageConfig | DecisionConfig) -> str:
    """Identify one stage configuration, including a changed key."""
    key_hash = hashlib.sha256(stage.resolve_key().encode("utf-8")).hexdigest()
    raw = "\0".join((stage.format, stage.url, stage.model, stage.api_key_env, key_hash))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _note_failure(
    stage: StageConfig | DecisionConfig, name: str, exc: ProviderError
) -> None:
    """Disable a stage after a configuration error (bad key, URL, or model)."""
    if exc.retryable:
        return
    if exc.status_code is not None and exc.status_code not in _CONFIG_ERROR_STATUS:
        return
    key = _stage_fingerprint(stage)
    with _STATE_LOCK:
        _DISABLED[key] = time.monotonic() + _DISABLE_SECONDS
    logger.warning(
        "sem_reranker.%s disabled for %ss after HTTP %s",
        name,
        int(_DISABLE_SECONDS),
        exc.status_code,
    )


def _bm25_scores(
    query: str,
    results: list[t.Any],
    search: t.Any,
) -> list[float | None] | None:
    active = getattr(search, "user_plugins", None)
    if active is not None and "bm25_reranker" not in list(active):
        return None

    try:
        from searxng_bm25_reranker import score_results  # ty: ignore[unresolved-import]
    except ImportError:
        return None

    try:
        return score_results(query, results)
    except Exception:
        logger.exception("BM25 scoring failed, continuing with neural scores only")
        return None


def _apply_bm25_url_priority(
    fused: list[Result],
    results: list[t.Any],
) -> list[Result]:
    try:
        from searxng_bm25_reranker import (  # ty: ignore[unresolved-import]
            _apply_url_priority,
            _compile_url_priority,
            _plugin_settings,
        )
    except ImportError:
        return fused

    patterns = _compile_url_priority(
        _plugin_settings("bm25_reranker").get("url_priority")
    )
    if not patterns:
        return fused
    return _apply_url_priority(fused, results, patterns)


def _text(result: t.Any) -> str:
    title = _get_text(result, "title")
    content = _get_text(result, "content")
    return (title + "\n" + content).strip()


def _get_text(result: t.Any, field: str) -> str:
    """Extract a text field and strip engine HTML before sending it out."""
    try:
        value = result[field]
    except (KeyError, IndexError, TypeError):
        value = getattr(result, field, "")
    if not isinstance(value, str):
        return ""
    return _TAG_RE.sub(" ", html_lib.unescape(value))


def _settings() -> t.Mapping[str, t.Any]:
    """Read SearXNG settings when available; return an empty mapping otherwise."""
    try:
        from searx import settings  # ty: ignore[unresolved-import]
    except ImportError:
        return {}
    return settings
