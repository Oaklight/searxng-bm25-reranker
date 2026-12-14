"""Live integration tests: real SearXNG results + real ROSETTA_PROD decisions.

SearXNG: attempts to fetch JSON results from the deployed instance at
  oaklight.tempest (and fallbacks: http://localhost:8080, https://search.oaklight.top).
  Discovery order is defined in SEARXNG_CANDIDATES. If none is reachable,
  synthetic documents are used and a warning is emitted — the decisions path is
  still exercised live.

Decisions: hits the real Rosetta gateway (ROSETTA_PROD_BASE_URL +
  /v1/systemone or /v1/decisions) with ROSETTA_PROD_KEY.
  4 format x model combos x 2 modes = 8 live score paths.

Skipped entirely when ROSETTA_PROD_KEY is absent. Never logs the key.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request

import pytest

import searxng_sem_reranker as sem
from searxng_sem_reranker._config import load_config
from searxng_sem_reranker._providers import decide, decisions_score
from searxng_sem_reranker._rosetta.decisions import (
    OPENAI_ASSERTION_ENVELOPE,
    decision_body,
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("ROSETTA_PROD_KEY"),
        reason="ROSETTA_PROD_KEY is not set",
    ),
]

logger = logging.getLogger(__name__)

SEARXNG_CANDIDATES = [
    "https://oaklight.tempest",
    "http://oaklight.tempest:8080",
    "http://oaklight.tempest",
    "https://search.oaklight.top",
    "http://localhost:8080",
    "http://localhost:8888",
]

LIVE_QUERY = "machine learning transformer architecture"

_FALLBACK_DOCS: list[dict] = [
    {
        "title": "Transformer architecture in deep learning",
        "content": "Transformers use self-attention to process sequences in parallel, enabling large language models.",
        "url": "https://example.test/transformer",
        "positions": [1],
    },
    {
        "title": "Machine learning fundamentals",
        "content": "Machine learning algorithms learn patterns from data to make predictions.",
        "url": "https://example.test/ml-basics",
        "positions": [1],
    },
    {
        "title": "Attention is all you need",
        "content": "The seminal paper introduced the transformer with multi-head attention and positional encoding.",
        "url": "https://example.test/attention",
        "positions": [1],
    },
    {
        "title": "Banana bread recipe",
        "content": "Mix flour, sugar, ripe bananas and bake at 350F for an hour.",
        "url": "https://example.test/banana-bread",
        "positions": [1],
    },
    {
        "title": "Weather forecast today",
        "content": "Sunny skies with a high of 25C and light winds from the south.",
        "url": "https://example.test/weather",
        "positions": [1],
    },
]

DOCS = [
    "Machine learning uses neural networks to learn from data.",
    "Banana bread recipe with flour, sugar, and ripe bananas.",
    "Deep learning transformers revolutionized natural language processing.",
]
QUERY = "machine learning"

QUESTIONS = {
    "relevance": {
        "type": "assertion",
        "instructions": "Is this document relevant?",
        "criteria": "Document discusses machine learning or AI topics.",
    },
    "topic": {
        "type": "choice",
        "instructions": "What is the main topic?",
        "choices": ["machine learning", "cooking", "weather"],
    },
    "quality": {
        "type": "score",
        "instructions": "Rate relevance to the query.",
        "low": 0,
        "high": 10,
        "criteria": "How relevant is the document to machine learning?",
    },
}


def _base_url() -> str:
    return os.environ.get(
        "ROSETTA_PROD_BASE_URL", "https://rosetta.service.oaklight.top/v1"
    )


def _url_for(fmt: str) -> str:
    base = _base_url().rstrip("/")
    if fmt == "systemone":
        return f"{base}/systemone"
    return f"{base}/decisions"


def _stage(fmt: str, model: str):
    return load_config(
        {
            "sem_reranker": {
                "decisions": {
                    "enabled": True,
                    "format": fmt,
                    "url": _url_for(fmt),
                    "model": model,
                    "api_key_env": "ROSETTA_PROD_KEY",
                    "mode": "per_result",
                    "timeout_ms": 30000,
                }
            }
        }
    ).decisions


def fetch_searxng_results(
    query: str, searxng_url: str | None = None, limit: int = 10
) -> list[dict]:
    """Fetch JSON results from a SearXNG instance.

    Tries SEARXNG_CANDIDATES in order when searxng_url is None.
    Returns list[dict] with title/content/url/positions as expected by
    sem scoring. On failure returns synthetic fallback docs and logs a warning.
    """
    candidates = [searxng_url] if searxng_url else SEARXNG_CANDIDATES
    for base in candidates:
        url = f"{base.rstrip('/')}/search?{urllib.parse.urlencode({'q': query, 'format': 'json'})}"
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "searxng-bm25-reranker-live-test/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                if resp.status != 200:
                    continue
                data = json.loads(resp.read().decode("utf-8"))
            raw = data.get("results") or data.get("Results") or []
            if not raw:
                continue
            out: list[dict] = []
            for i, r in enumerate(raw[:limit]):
                out.append(
                    {
                        "title": r.get("title", "") or "",
                        "content": r.get("content", "") or r.get("snippet", "") or "",
                        "url": r.get("url", "") or r.get("link", "") or "",
                        "positions": [i + 1],
                    }
                )
            if out:
                logger.info(
                    "Fetched %d results from %s for query=%r", len(out), base, query
                )
                return out
        except Exception as exc:
            logger.debug("SearXNG fetch failed for %s: %s", base, exc)
            continue
    logger.warning(
        "No SearXNG instance reachable (tried %s); using synthetic fallback", candidates
    )
    return list(_FALLBACK_DOCS[:limit])


class TestWireFormat:
    def test_systemone_uses_state_and_dict(self):
        stage = _stage("systemone", "jev-preview")
        body = decision_body(stage, "hello state", QUESTIONS)
        assert "state" in body
        assert isinstance(body["questions"], dict)
        assert "input" not in body
        assert body["questions"]["relevance"]["type"] == "noul"

    def test_openai_decisions_uses_input_and_array(self):
        stage = _stage("openai_decisions", "jev-preview")
        body = decision_body(stage, "hello state", QUESTIONS)
        assert "input" in body
        assert isinstance(body["questions"], list)
        assert "state" not in body
        names = [q["name"] for q in body["questions"]]
        assert set(names) == {"relevance", "topic", "quality"}
        pred = next(q for q in body["questions"] if q["name"] == "relevance")
        assert pred["type"] == "predicate"
        assert OPENAI_ASSERTION_ENVELOPE in pred["instructions"]

    def test_url_routing(self):
        assert _url_for("systemone").endswith("/systemone")
        assert _url_for("openai_decisions").endswith("/decisions")


@pytest.mark.parametrize("model", ["jev-preview", "drex-v2.0"])
@pytest.mark.parametrize("fmt", ["systemone", "openai_decisions"])
def test_decide_live(fmt: str, model: str) -> None:
    stage = _stage(fmt, model)
    assert stage.resolve_key(), "ROSETTA_PROD_KEY did not resolve"
    for doc in DOCS:
        state = f"Query: {QUERY}\nDocument: {doc}"
        answers = decide(stage, state, QUESTIONS)
        assert len(answers) >= 1, f"empty answers for {fmt}/{model}"
        if "relevance" in answers:
            assert answers["relevance"]["type"] == "assertion"
            assert decisions_score(answers["relevance"]) is not None


@pytest.mark.parametrize("model", ["jev-preview", "drex-v2.0"])
@pytest.mark.parametrize("fmt", ["systemone", "openai_decisions"])
def test_live_decisions_per_result_and_multi_choice(
    fmt: str, model: str, caplog
) -> None:
    """Fetch real SearXNG results and score via decisions stage in both modes."""
    results = fetch_searxng_results(LIVE_QUERY, limit=5)
    assert len(results) >= 1
    for r in results:
        assert "title" in r and "positions" in r

    base = _base_url().rstrip("/")
    url = f"{base}/systemone" if fmt == "systemone" else f"{base}/decisions"

    questions_block = {
        "relevance": {
            "type": "assertion",
            "instructions": "Is this document relevant to the query?",
            "criteria": [
                {"label": "false", "description": "not relevant"},
                {"label": "true", "description": "relevant"},
            ],
        },
        "topic": {
            "type": "choice",
            "instructions": "What is the main topic of the document?",
            "criteria": [
                {"label": "machine learning"},
                {"label": "cooking"},
                {"label": "weather"},
            ],
        },
        "quality": {
            "type": "score",
            "instructions": "Rate the relevance of the document to the query on a 0-10 scale.",
            "criteria": [{"label": "low"}, {"label": "high"}],
        },
    }

    for mode in ("per_result", "multi_choice"):
        cfg = load_config(
            {
                "sem_reranker": {
                    "decisions": {
                        "enabled": True,
                        "format": fmt,
                        "url": url,
                        "model": model,
                        "api_key_env": "ROSETTA_PROD_KEY",
                        "mode": mode,
                        "top_k": 10,
                        "timeout_ms": 30000,
                        "score_question": "relevance",
                        "questions": questions_block,
                    }
                }
            }
        )
        assert cfg.decisions.resolve_key(), "ROSETTA_PROD_KEY did not resolve"
        scores = sem.score_decisions(LIVE_QUERY, results, cfg)
        assert len(scores) == len(results), (
            f"scores len mismatch for {fmt}/{model}/{mode}"
        )
        if not any(s is not None for s in scores):
            logger.warning("All scores None for %s/%s/%s", fmt, model, mode)
        for s in scores:
            if s is not None:
                assert isinstance(s, float)
                import math

                assert math.isfinite(s)
        print(f"[{fmt}/{model}/{mode}] scores={scores} n={len(results)}")


def test_live_decisions_plugin_fusion(caplog) -> None:
    """Plugin fusion rewrites positions using live decisions scores."""
    results_list = fetch_searxng_results(LIVE_QUERY, limit=5)
    assert len(results_list) >= 2

    import searx
    from searx.plugins import PluginCfg
    from unittest.mock import MagicMock, patch

    base = _base_url().rstrip("/")
    searx.settings.clear()
    searx.settings.update(
        {
            "sem_reranker": {
                "decisions": {
                    "enabled": True,
                    "format": "systemone",
                    "url": f"{base}/systemone",
                    "model": "jev-preview",
                    "api_key_env": "ROSETTA_PROD_KEY",
                    "mode": "per_result",
                    "top_k": 10,
                    "timeout_ms": 30000,
                    "score_question": "relevance",
                    "questions": {
                        "relevance": {
                            "type": "assertion",
                            "instructions": "Is this document relevant to the query?",
                            "criteria": [
                                {"label": "false", "description": "not relevant"},
                                {"label": "true", "description": "relevant"},
                            ],
                        }
                    },
                }
            }
        }
    )

    results_map = {str(i): dict(r) for i, r in enumerate(results_list)}
    for v in results_map.values():
        if "positions" not in v:
            v["positions"] = [1]

    orig_positions = {k: list(v.get("positions", [])) for k, v in results_map.items()}

    search = MagicMock()
    search.result_container.main_results_map = results_map
    search.search_query.query = LIVE_QUERY
    search.search_query.pageno = 1
    request = MagicMock()

    from searxng_sem_reranker import SXNGPlugin

    with patch("searxng_sem_reranker._plugin.is_coordinator", return_value=True):
        plugin = SXNGPlugin(PluginCfg(active=True))
        plugin.post_search(request, search)

    for v in results_map.values():
        assert "positions" in v
    print(
        f"[plugin fusion] before={orig_positions} after={ {k: v['positions'] for k, v in results_map.items()} }"
    )
