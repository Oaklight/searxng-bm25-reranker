"""Settings access for the reranker.

SearXNG is not required to import this module.  ``searx.settings`` is imported
lazily inside the accessors, and every reader falls back to safe defaults
when SearXNG is absent or the settings block is missing or malformed, so a bad
value never takes the reranker down.
"""

from __future__ import annotations

import logging
import math
import typing as t

logger = logging.getLogger(__name__)

# Tuning defaults. Each one can be overridden per instance in settings.yml via a
# top-level block keyed by the plugin id, e.g.
#   bm25_reranker: { rrf_k: 10 }
# Values must be numbers >= 1.
DEFAULTS: dict[str, float] = {
    # RRF constant. The Cormack et al. default of 60 was tuned on retrieval runs
    # of ~1000 candidates; SearXNG pages hold ~30, where 60 flattens rank 1
    # against rank 30 to 1.48x and mutes the relevance signal.
    "rrf_k": 20.0,
    "engine_weight": 1.0,
    "bm25_weight": 1.0,
    "title_weight": 2.0,
    "content_weight": 1.0,
    "url_weight": 0.5,
}

_COORDINATORS = ("bm25_reranker", "sem_reranker")


def _settings() -> t.Mapping[str, t.Any]:
    """Return SearXNG's settings mapping, or an empty mapping when absent."""
    try:
        from searx import settings  # ty: ignore[unresolved-import]
    except ImportError:
        return {}
    return settings


def _plugin_settings(plugin_id: str) -> t.Mapping[str, t.Any]:
    """Read a plugin's own settings block from SearXNG's settings.

    Plugin-specific options do not live under ``plugins:`` -- that mapping
    only carries ``active``, and ``PluginCfg`` is a dataclass that rejects
    unknown keys. SearXNG's convention (see the in-tree hostnames plugin) is
    a top-level block keyed by the plugin id:

    .. code:: yaml

       bm25_reranker:
         url_priority:
           "(.*\\.)?arxiv\\.org$": 1.2

    Args:
        plugin_id: The plugin's :py:attr:`Plugin.id`.

    Returns:
        The settings mapping, or an empty mapping when the block is absent
        or is not a mapping.
    """
    block = _settings().get(plugin_id)
    if not isinstance(block, t.Mapping):
        return {}
    return block


def _read_setting(
    name: str,
    config: t.Mapping[str, t.Any],
    *,
    integer: bool = False,
    minimum: float = 1.0,
) -> float:
    """Read one numeric tunable from a settings mapping with safe fallback."""
    raw = config.get(name)
    if raw is None:
        return DEFAULTS[name]
    if isinstance(raw, bool):
        logger.warning("Invalid %s=%r, using %s", name, raw, DEFAULTS[name])
        return DEFAULTS[name]
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r, using %s", name, raw, DEFAULTS[name])
        return DEFAULTS[name]
    if value < minimum:
        logger.warning(
            "%s must be >= %s, got %r, using %s", name, minimum, raw, DEFAULTS[name]
        )
        return DEFAULTS[name]
    if integer and not value.is_integer():
        logger.warning(
            "%s must be an integer, got %r, using %s", name, raw, DEFAULTS[name]
        )
        return DEFAULTS[name]
    return value


def _coordinator_setting() -> str | None:
    block = _settings().get("rerankers")
    if not isinstance(block, t.Mapping):
        return None
    value = block.get("coordinator")
    if isinstance(value, str) and value in _COORDINATORS:
        return value
    if value is not None:
        logger.warning(
            "Invalid rerankers.coordinator=%r; expected one of %s",
            value,
            ", ".join(_COORDINATORS),
        )
    return None


def _is_coordinator(search: t.Any, own_id: str) -> bool:
    """Decide whether this plugin should do the work for this request.

    ``search.user_plugins`` is absent in unit tests and in non-web callers; in
    that case the running plugin coordinates.
    """
    active = getattr(search, "user_plugins", None)
    if active is None:
        return True

    active = list(active)
    configured = _coordinator_setting()

    if configured is not None:
        if configured in active:
            return configured == own_id
        logger.warning(
            "rerankers.coordinator=%s is not active; %s coordinates instead",
            configured,
            own_id,
        )
        return True

    if "bm25_reranker" in active and "sem_reranker" in active:
        logger.warning(
            "Both rerankers are active and rerankers.coordinator is unset; "
            "sem_reranker coordinates"
        )
        return own_id == "sem_reranker"

    return True


def _neural_weight() -> float:
    block = _settings().get("sem_reranker")
    if not isinstance(block, t.Mapping):
        return 1.0
    fusion = block.get("fusion")
    if not isinstance(fusion, t.Mapping):
        return 1.0
    raw = fusion.get("neural_weight")
    if raw is None or isinstance(raw, bool):
        return 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(value) or value < 0:
        return 1.0
    return value
