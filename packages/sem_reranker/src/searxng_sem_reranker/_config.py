"""Settings parsing for the semantic reranker.

There are no provider presets.  Each stage declares its full endpoint URL, key,
format, and model explicitly, so embedding and rerank can come from different
hosts and use different keys.

SearXNG does not validate unknown top-level settings blocks, so this module
validates every value itself and falls back to a safe default with a warning.
"""

from __future__ import annotations

import logging
import math
import os
import typing as t
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

EMBED_FORMATS = ("openai", "cohere", "jina", "voyage")
RERANK_FORMATS = ("jina", "cohere", "voyage")
DECISION_FORMATS = ("systemone", "openai_decisions")
DECISION_MODES = ("per_result", "multi_choice")


@dataclass(frozen=True)
class StageConfig:
    enabled: bool
    format: str
    url: str
    model: str
    api_key_env: str
    api_key: str = field(repr=False)
    top_k: int
    weight: float
    max_chars: int
    max_tokens: int
    timeout_ms: int
    query_prefix: str
    document_prefix: str

    def resolve_key(self) -> str:
        """Return the env key first, then the settings value."""
        env_value = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        return env_value or self.api_key


@dataclass(frozen=True)
class DecisionEntryConfig:
    label: str
    description: str = ""


@dataclass(frozen=True)
class DecisionQuestionConfig:
    type: str  # "assertion" | "choice" | "score"
    instructions: str
    criteria: tuple[DecisionEntryConfig, ...] = ()
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class DecisionConfig:
    enabled: bool
    format: str
    url: str
    model: str
    api_key_env: str
    api_key: str = field(repr=False)
    top_k: int = 10
    weight: float = 1.0
    max_chars: int = 4000
    max_tokens: int = 0
    timeout_ms: int = 3000
    mode: str = "per_result"
    questions: dict[str, DecisionQuestionConfig] = field(default_factory=dict)
    score_question: str = ""

    def resolve_key(self) -> str:
        env_value = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        return env_value or self.api_key


@dataclass(frozen=True)
class FusionConfig:
    rrf_k: int = 20
    engine_weight: float = 1.0
    bm25_weight: float = 1.0
    neural_weight: float = 1.0
    decision_weight: float = 1.0


@dataclass(frozen=True)
class CacheConfig:
    ttl: int = 300
    max_entries: int = 512


@dataclass(frozen=True)
class Config:
    embedding: StageConfig
    rerank: StageConfig
    fusion: FusionConfig
    cache: CacheConfig
    decisions: DecisionConfig


def load_config(settings: t.Mapping[str, t.Any]) -> Config:
    """Build a validated config from the ``sem_reranker:`` settings block."""
    block = settings.get("sem_reranker")
    if not isinstance(block, t.Mapping):
        block = {}

    return Config(
        embedding=_stage(
            block.get("embedding"),
            EMBED_FORMATS,
            "embedding",
            default_top_k=0,
        ),
        rerank=_stage(
            block.get("rerank"),
            RERANK_FORMATS,
            "rerank",
            default_top_k=10,
        ),
        decisions=_decisions(block.get("decisions")),
        fusion=_fusion(block.get("fusion")),
        cache=_cache(block.get("cache")),
    )


def _stage(
    raw: t.Any,
    formats: tuple[str, ...],
    name: str,
    *,
    default_top_k: int,
) -> StageConfig:
    if not isinstance(raw, t.Mapping):
        raw = {}

    return StageConfig(
        enabled=_bool(raw.get("enabled"), False, f"{name}.enabled"),
        format=_choice(raw.get("format"), formats, f"{name}.format"),
        url=_url(raw.get("url"), f"{name}.url"),
        model=_string(raw.get("model"), "", f"{name}.model"),
        api_key_env=_string(raw.get("api_key_env"), "", f"{name}.api_key_env"),
        api_key=_string(raw.get("api_key"), "", f"{name}.api_key"),
        top_k=_int(raw.get("top_k"), default_top_k, 0, f"{name}.top_k"),
        weight=_float(raw.get("weight"), 1.0, 0.0, f"{name}.weight"),
        max_chars=_int(raw.get("max_chars"), 4000, 1, f"{name}.max_chars"),
        max_tokens=_int(raw.get("max_tokens"), 0, 0, f"{name}.max_tokens"),
        timeout_ms=_int(raw.get("timeout_ms"), 3000, 1, f"{name}.timeout_ms"),
        query_prefix=_string(raw.get("query_prefix"), "", f"{name}.query_prefix"),
        document_prefix=_string(
            raw.get("document_prefix"), "", f"{name}.document_prefix"
        ),
    )


def _fusion(raw: t.Any) -> FusionConfig:
    if not isinstance(raw, t.Mapping):
        raw = {}
    return FusionConfig(
        rrf_k=_int(raw.get("rrf_k"), 20, 1, "fusion.rrf_k"),
        engine_weight=_float(
            raw.get("engine_weight"), 1.0, 0.0, "fusion.engine_weight"
        ),
        bm25_weight=_float(raw.get("bm25_weight"), 1.0, 0.0, "fusion.bm25_weight"),
        neural_weight=_float(
            raw.get("neural_weight"), 1.0, 0.0, "fusion.neural_weight"
        ),
        decision_weight=_float(
            raw.get("decision_weight"), 1.0, 0.0, "fusion.decision_weight"
        ),
    )


def _cache(raw: t.Any) -> CacheConfig:
    if not isinstance(raw, t.Mapping):
        raw = {}
    return CacheConfig(
        ttl=_int(raw.get("ttl"), 300, 0, "cache.ttl"),
        max_entries=_int(raw.get("max_entries"), 512, 1, "cache.max_entries"),
    )


def _decisions(raw: t.Any) -> DecisionConfig:
    if not isinstance(raw, t.Mapping):
        raw = {}
    mode = _choice(raw.get("mode"), DECISION_MODES, "decisions.mode") or "per_result"
    return DecisionConfig(
        enabled=_bool(raw.get("enabled"), False, "decisions.enabled"),
        format=_choice(raw.get("format"), DECISION_FORMATS, "decisions.format"),
        url=_url(raw.get("url"), "decisions.url"),
        model=_string(raw.get("model"), "", "decisions.model"),
        api_key_env=_string(raw.get("api_key_env"), "", "decisions.api_key_env"),
        api_key=_string(raw.get("api_key"), "", "decisions.api_key"),
        top_k=_int(raw.get("top_k"), 10, 0, "decisions.top_k"),
        weight=_float(raw.get("weight"), 1.0, 0.0, "decisions.weight"),
        max_chars=_int(raw.get("max_chars"), 4000, 1, "decisions.max_chars"),
        max_tokens=_int(raw.get("max_tokens"), 0, 0, "decisions.max_tokens"),
        timeout_ms=_int(raw.get("timeout_ms"), 3000, 1, "decisions.timeout_ms"),
        mode=mode,
        questions=_questions(raw.get("questions")),
        score_question=_string(
            raw.get("score_question"), "", "decisions.score_question"
        ),
    )


def _questions(raw: t.Any) -> dict[str, DecisionQuestionConfig]:
    if not isinstance(raw, t.Mapping):
        if raw is not None:
            logger.warning(
                "sem_reranker.decisions.questions=%r is not a mapping; using {}", raw
            )
        return {}
    out: dict[str, DecisionQuestionConfig] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            logger.warning(
                "sem_reranker.decisions.questions key %r is not a non-empty string; skipping",
                key,
            )
            continue
        q = _question_entry(value, f"decisions.questions.{key}")
        if q is not None:
            out[key] = q
    return out


def _question_entry(raw: t.Any, name: str) -> DecisionQuestionConfig | None:
    if not isinstance(raw, t.Mapping):
        logger.warning("sem_reranker.%s=%r is not a mapping; skipping", name, raw)
        return None
    qtype = raw.get("type")
    if qtype not in ("assertion", "choice", "score"):
        logger.warning(
            "sem_reranker.%s.type=%r is not one of assertion, choice, score; skipping",
            name,
            qtype,
        )
        return None
    instructions = raw.get("instructions")
    if not isinstance(instructions, str) or not instructions.strip():
        logger.warning(
            "sem_reranker.%s.instructions is missing or empty; skipping", name
        )
        return None
    # support 'choices' alias for criteria (live test uses choices for type=choice)
    criteria_raw = raw.get("criteria")
    if criteria_raw is None and raw.get("choices") is not None:
        criteria_raw = raw.get("choices")
    # criteria may be a plain string (IR shape) — wrap as single criterion for assertion/score
    if isinstance(criteria_raw, str):
        # store as criteria string via a single entry with that string as label? Instead keep as one entry
        # but _questions_to_rosetta will emit it as string; handle via special marker: empty description
        # Use DecisionEntryConfig with label=criteria string
        criteria: list[DecisionEntryConfig] = [
            DecisionEntryConfig(label=criteria_raw, description="")
        ]
    elif criteria_raw is not None:
        criteria = []
        if not isinstance(criteria_raw, list):
            logger.warning(
                "sem_reranker.%s.criteria=%r is not a list; ignoring",
                name,
                criteria_raw,
            )
        else:
            for idx, entry in enumerate(criteria_raw):
                if isinstance(entry, str):
                    criteria.append(DecisionEntryConfig(label=entry, description=""))
                    continue
                if not isinstance(entry, t.Mapping):
                    logger.warning(
                        "sem_reranker.%s.criteria[%d]=%r is not a mapping; skipping",
                        name,
                        idx,
                        entry,
                    )
                    continue
                label = entry.get("label")
                if label is None:
                    # allow plain value for string-choice shape {"value": ...}
                    label = entry.get("value") or entry.get("name")
                if label is None:
                    logger.warning(
                        "sem_reranker.%s.criteria[%d] has no label; skipping", name, idx
                    )
                    continue
                label_str = str(label)
                desc = entry.get("description", "")
                if desc is not None and not isinstance(desc, str):
                    desc = str(desc)
                criteria.append(
                    DecisionEntryConfig(label=label_str, description=desc or "")
                )
    else:
        criteria = []
    # validate per type
    if qtype == "assertion" and len(criteria) not in (0, 2):
        if criteria:
            logger.warning(
                "sem_reranker.%s: assertion criteria should be 0 or 2 entries, got %d; keeping",
                name,
                len(criteria),
            )
    if qtype in ("choice", "score") and len(criteria) == 0:
        logger.warning("sem_reranker.%s: %s needs criteria; skipping", name, qtype)
        return None
    low = raw.get("low")
    high = raw.get("high")
    try:
        low_v: float | None = float(low) if low is not None else None
    except (TypeError, ValueError):
        low_v = None
    try:
        high_v: float | None = float(high) if high is not None else None
    except (TypeError, ValueError):
        high_v = None
    return DecisionQuestionConfig(
        type=qtype,
        instructions=instructions,
        criteria=tuple(criteria),
        low=low_v,
        high=high_v,
    )


def _bool(raw: t.Any, default: bool, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return default
    logger.warning("sem_reranker.%s=%r is not a bool; using %r", name, raw, default)
    return default


def _int(raw: t.Any, default: int, minimum: int, name: str) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        logger.warning("sem_reranker.%s=%r is not a number", name, raw)
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        logger.warning(
            "sem_reranker.%s=%r is not a number; using %r", name, raw, default
        )
        return default
    if value < minimum:
        logger.warning(
            "sem_reranker.%s must be >= %d, got %r; using %r",
            name,
            minimum,
            raw,
            default,
        )
        return default
    return value


def _float(raw: t.Any, default: float, minimum: float, name: str) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool):
        logger.warning("sem_reranker.%s=%r is not a number", name, raw)
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        logger.warning(
            "sem_reranker.%s=%r is not a number; using %r", name, raw, default
        )
        return default
    if not math.isfinite(value) or value < minimum:
        logger.warning(
            "sem_reranker.%s must be >= %s, got %r; using %r",
            name,
            minimum,
            raw,
            default,
        )
        return default
    return value


def _string(raw: t.Any, default: str, name: str) -> str:
    if raw is None:
        return default
    if isinstance(raw, str):
        return raw
    logger.warning("sem_reranker.%s=%r is not a string; using %r", name, raw, default)
    return default


def _choice(raw: t.Any, choices: tuple[str, ...], name: str) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str) and raw in choices:
        return raw
    logger.warning(
        "sem_reranker.%s=%r is not one of %s; stage will be skipped",
        name,
        raw,
        ", ".join(choices),
    )
    return ""


def _url(raw: t.Any, name: str) -> str:
    if raw is None or raw == "":
        return ""
    if isinstance(raw, str) and raw.startswith(("http://", "https://")):
        return raw
    logger.warning(
        "sem_reranker.%s=%r is not an HTTP URL; stage will be skipped", name, raw
    )
    return ""
