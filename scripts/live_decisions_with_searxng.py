#!/usr/bin/env python3
"""Live test: fetch SearXNG results and rerank via Rosetta decisions."""

import os
import time
import json
import urllib.request
import urllib.parse

SEARXNG_BASE = "https://searxng.service.oaklight.top"
QUERIES = [
    "python asyncio",
    "rust ownership borrow checker",
    "machine learning transformer",
]
MODELS = ["jev-preview", "drex-v2.0"]
FORMATS = ["systemone", "openai_decisions"]
MODES = ["per_result", "multi_choice"]


def fetch_searxng(query, n=10):
    url = f"{SEARXNG_BASE}/search?q={urllib.parse.quote(query)}&format=json"
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": "live-test/1.0"}
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.loads(r.read().decode())
    results = data.get("results", [])[:n]
    out = []
    for i, r in enumerate(results):
        out.append(
            {
                "title": r.get("title", ""),
                "content": r.get("content", "") or r.get("snippet", ""),
                "url": r.get("url", ""),
                "positions": [i + 1],
                "engines": r.get("engines", []),
            }
        )
    return out


def _url_for(fmt):
    base = os.environ.get(
        "ROSETTA_PROD_BASE_URL", "https://rosetta.service.oaklight.top/v1"
    ).rstrip("/")
    return f"{base}/systemone" if fmt == "systemone" else f"{base}/decisions"


def make_config(model, fmt, mode, qtype):
    from searxng_sem_reranker._config import (
        Config,
        StageConfig,
        DecisionConfig,
        DecisionQuestionConfig,
        DecisionEntryConfig,
        FusionConfig,
        CacheConfig,
    )

    if qtype == "assertion":
        q = DecisionQuestionConfig(
            type="assertion",
            instructions="Is this document relevant to the query?",
            criteria=(
                DecisionEntryConfig(
                    label="irrelevant",
                    description="document is not relevant to the query",
                ),
                DecisionEntryConfig(
                    label="relevant", description="document is relevant to the query"
                ),
            ),
        )
    elif qtype == "choice":
        q = DecisionQuestionConfig(
            type="choice",
            instructions="What is the main topic of the document?",
            criteria=(
                DecisionEntryConfig(label="irrelevant"),
                DecisionEntryConfig(label="somewhat relevant"),
                DecisionEntryConfig(label="highly relevant"),
            ),
        )
    else:
        q = DecisionQuestionConfig(
            type="score",
            instructions="Rate relevance 0-10.",
            criteria=(
                DecisionEntryConfig(label="low", description="not relevant"),
                DecisionEntryConfig(label="high", description="highly relevant"),
            ),
        )

    emb = StageConfig(
        enabled=False,
        format="",
        url="",
        model="",
        api_key_env="",
        api_key="",
        top_k=0,
        weight=1,
        max_chars=4000,
        max_tokens=0,
        timeout_ms=3000,
        query_prefix="",
        document_prefix="",
    )
    dec = DecisionConfig(
        enabled=True,
        format=fmt,
        url=_url_for(fmt),
        model=model,
        api_key_env="ROSETTA_PROD_KEY",
        api_key="",
        top_k=8,
        weight=1,
        max_chars=2000,
        max_tokens=0,
        timeout_ms=30000,
        mode=mode,
        questions={"q1": q},
        score_question="q1",
    )
    return Config(
        embedding=emb,
        rerank=emb,
        fusion=FusionConfig(),
        cache=CacheConfig(ttl=60, max_entries=512),
        decisions=dec,
    )


def test_one(query, results, model, fmt, mode, qtype):
    from searxng_sem_reranker import score_decisions, rank_by_score

    cfg = make_config(model, fmt, mode, qtype)
    t0 = time.time()
    try:
        scores = score_decisions(query, results, config=cfg)
        elapsed = time.time() - t0
        ranked = rank_by_score(scores)
        return scores, ranked, elapsed, None
    except Exception as e:
        return None, None, time.time() - t0, f"{type(e).__name__}: {e}"


print("Fetching SearXNG results...")
all_results = {}
for q in QUERIES:
    res = fetch_searxng(q, n=10)
    all_results[q] = res
    print(
        f"  {q!r}: {len(res)} results, e.g. {res[0]['title'][:60] if res else 'empty'}"
    )
print(f"ROSETTA_PROD_BASE_URL={os.environ.get('ROSETTA_PROD_BASE_URL', '')}")
print(f"ROSETTA_PROD_KEY set: {bool(os.environ.get('ROSETTA_PROD_KEY'))}")
print(
    f"jev urls: systemone={_url_for('systemone')} openai={_url_for('openai_decisions')}"
)
print()

rows = []
for q in QUERIES:
    results = all_results[q]
    # show original order titles
    print(f"\n=== Query: {q!r} ===")
    print("Original order (top 5):")
    for i, r in enumerate(results[:5]):
        print(f"  {i}: {r['title'][:70]}")
    for model in MODELS:
        for fmt in FORMATS:
            for mode in MODES:
                for qtype in ["assertion", "choice", "score"]:
                    label = f"{model}/{fmt}/{mode}/{qtype}"
                    scores, ranked, elapsed, err = test_one(
                        q, results, model, fmt, mode, qtype
                    )
                    if err:
                        print(f"[ERR {elapsed:.1f}s] {label}: {err[:300]}")
                        rows.append(
                            (q, model, fmt, mode, qtype, elapsed, err, None, None)
                        )
                    else:
                        top_titles = (
                            [results[i]["title"][:50] for i in ranked[:5]]
                            if ranked
                            else []
                        )
                        sc_vals = [round(s, 3) for s in scores if s is not None][:5]
                        print(
                            f"[OK {elapsed:.1f}s] {label} scores={sc_vals} ranked={ranked[:5] if ranked else []} top={top_titles}"
                        )
                        rows.append(
                            (q, model, fmt, mode, qtype, elapsed, None, ranked, scores)
                        )

print("\n=== Summary Table ===")
print(
    f"{'query':<18} {'model':<12} {'format':<16} {'mode':<12} {'qtype':<10} {'lat':>5} status"
)
for r in rows:
    q, model, fmt, mode, qtype, elapsed, err, ranked, scores = r
    status = (
        err[:50]
        if err
        else f"ranked={ranked[:3] if ranked else []} scores={[round(s, 2) for s in (scores or []) if s is not None][:3]}"
    )
    print(
        f"{q[:18]:<18} {model:<12} {fmt:<16} {mode:<12} {qtype:<10} {elapsed:5.1f} {status}"
    )
