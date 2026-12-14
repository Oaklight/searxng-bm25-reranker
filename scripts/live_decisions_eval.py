import os
import json
import time
import urllib.request
import urllib.parse
import urllib.error

import searxng_sem_reranker as sem
from searxng_sem_reranker import load_config

SEARXNG_URL = "https://searxng.service.oaklight.top"

# Rosetta env - ROSETTA_PROD_* is the source of truth; ROSETTA_* aliases if set.
ROSETTA_BASE_URL = (
    os.environ.get("ROSETTA_PROD_BASE_URL")
    or os.environ.get("ROSETTA_BASE_URL")
    or "https://rosetta.service.oaklight.top/v1"
)
# Normalize: strip trailing /v1 if present for consistent joining
base = ROSETTA_BASE_URL.rstrip("/")
# Provide list with one normalized base for iteration
MODELS = ["jev-preview", "drex-v2.0"]
FORMATS = ["systemone"]


def fetch_searxng(query, limit=10):
    url = f"{SEARXNG_URL}/search?q={urllib.parse.quote(query)}&format=json&language=en"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "live-decisions-eval/1"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode())
    except Exception as e:
        print(f"  fetch error for '{query}': {e}")
        return []
    results = data.get("results", [])[:limit]
    # Normalize to dicts with the fields _text() expects (title/content/url)
    out = []
    for i, r in enumerate(results):
        out.append(
            {
                "title": r.get("title", ""),
                "content": r.get("content", "") or r.get("summary", ""),
                "url": r.get("url", ""),
                "engine": r.get("engine", ""),
                "_orig_pos": i + 1,
            }
        )
    return out


def make_settings(format_name, model, mode, score_question=""):
    base_url = ROSETTA_BASE_URL.rstrip("/")
    # Endpoint: /v1/systemone or /v1/decisions
    suffix = "/v1/systemone" if format_name == "systemone" else "/v1/decisions"
    # If base already ends with /v1, we need to avoid doubling. Reconstruct from known host.
    # base is like https://rosetta.service.oaklight.top/v1 -> host is without /v1
    host = base[:-3] if base.endswith("/v1") else base
    url = host + suffix

    # load_config expects settings dict with sem_reranker block
    # Use ROSETTA_PROD_KEY if set, else ROSETTA_API_KEY
    key_env = (
        "ROSETTA_PROD_KEY" if os.environ.get("ROSETTA_PROD_KEY") else "ROSETTA_API_KEY"
    )

    questions = {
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
            "choices": [
                {"label": "tech", "description": "technology"},
                {"label": "cooking", "description": "cooking"},
                {"label": "other"},
            ],
        },
        "quality": {
            "type": "score",
            "instructions": "Rate relevance of the document to the query on a scale from 1 to 5",
            "low": 1,
            "high": 5,
        },
    }
    settings = {
        "sem_reranker": {
            "decisions": {
                "enabled": True,
                "format": format_name,
                "url": url,
                "model": model,
                "api_key_env": key_env,
                "mode": mode,
                "questions": questions,
                "score_question": score_question or "quality",
                "timeout_ms": 30000,
                "max_chars": 3000,
                "top_k": 10,
            }
        }
    }
    return settings


# Quick check key is present (don't print it)
has_key = bool(os.environ.get("ROSETTA_PROD_KEY") or os.environ.get("ROSETTA_API_KEY"))
print(f"ROSETTA_BASE_URL={ROSETTA_BASE_URL}")
print(
    f"has_key={has_key} key_env={'ROSETTA_PROD_KEY' if os.environ.get('ROSETTA_PROD_KEY') else 'ROSETTA_API_KEY' if os.environ.get('ROSETTA_API_KEY') else 'NONE'}"
)
if not has_key:
    print("ERROR: no ROSETTA key in env. Source /home/pding/projects/llm-rosetta/.env")
    raise SystemExit(1)

queries = ["python asyncio", "rust ownership", "machine learning transformer"]

for query in queries:
    print(f"\n{'=' * 60}\nQuery: {query}\n{'=' * 60}")
    results = fetch_searxng(query, limit=10)
    print(f"Fetched {len(results)} results")
    for i, r in enumerate(results[:3]):
        print(f"  orig#{r['_orig_pos']} {r['title'][:70]}")

    if not results:
        continue

    # Build list of (format, model, mode) combos
    combos = []
    for fmt in FORMATS:
        for model in MODELS:
            # per_result for all
            combos.append((fmt, model, "per_result"))
    # add one multi_choice combo
    combos.append((FORMATS[0], MODELS[0], "multi_choice"))

    for fmt, model, mode in combos:
        print(f"\n  --- {fmt} / {model} / {mode} ---")
        settings = make_settings(fmt, model, mode)
        try:
            cfg = load_config(settings)
        except Exception as e:
            print(f"    load_config error: {e}")
            continue
        t0 = time.time()
        try:
            scores = sem.score_decisions(query, results, config=cfg)
        except Exception as e:
            print(f"    score_decisions error: {type(e).__name__}: {e}")
            continue
        dt = time.time() - t0
        print(
            f"    time={dt:.1f}s scores={['%.3f' % s if s is not None else 'None' for s in scores]}"
        )
        # Reranked order
        ranked = sorted(
            range(len(scores)), key=lambda i: (scores[i] is None, -(scores[i] or 0))
        )
        print(f"    orig order: {list(range(1, len(results) + 1))}")
        print(f"    new  order: {[r + 1 for r in ranked]}  (1-indexed orig positions)")
        top5 = ranked[:5]
        print("    top5:")
        for rank, idx in enumerate(top5, 1):
            s = scores[idx]
            t = results[idx]["title"][:60]
            sv = f"{s:.3f}" if s is not None else "None"
            print(f"      {rank}. score={sv} orig#{idx + 1} {t}")

print("\nDone.")
