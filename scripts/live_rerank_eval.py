"""Live decisions test with real SearXNG results — isolated per combo to avoid 300s disable."""

import json
import os
import subprocess
import sys
import urllib.request
import urllib.parse

QUERIES = ["machine learning", "python asyncio", "rust ownership"]
SEARXNG_URL = "https://searxng.service.oaklight.top/search"
MODELS = ["jev-preview", "drex-v2.0"]
FORMATS = ["systemone", "openai_decisions"]
MODES = ["per_result", "multi_choice"]
QUESTION_TYPES = ["assertion", "choice", "score"]

FORMAT_SUFFIX = {"systemone": "/v1/systemone", "openai_decisions": "/v1/decisions"}

QUESTIONS_PY = {
    "assertion": {
        "type": "assertion",
        "instructions": "Is this document relevant to the user query?",
        "criteria": [{"label": "yes"}, {"label": "no"}],
    },
    "choice": {
        "type": "choice",
        "instructions": "How relevant is this document to the query?",
        "criteria": [
            {"label": "highly relevant"},
            {"label": "somewhat relevant"},
            {"label": "not relevant"},
        ],
    },
    "score": {
        "type": "score",
        "instructions": "Rate relevance 0-5.",
        "criteria": [{"label": "low"}, {"label": "high"}],
    },
}


def fetch_results(query, n=5):
    url = f"{SEARXNG_URL}?q={urllib.parse.quote(query)}&format=json"
    with urllib.request.urlopen(url, timeout=15) as r:
        data = json.loads(r.read())
    return [
        {
            "title": r.get("title", ""),
            "content": r.get("content", "")[:800],
            "url": r.get("url", ""),
        }
        for r in data.get("results", [])[:n]
    ]


# Build URL correctly: base is .../v1, need .../v1/systemone
def build_url(fmt):
    base = os.environ.get(
        "ROSETTA_PROD_BASE_URL", "https://rosetta.service.oaklight.top/v1"
    ).rstrip("/")
    # suffix is /v1/systemone -> if base already ends with /v1, append /systemone or /decisions
    if base.endswith("/v1"):
        base = base[:-3]
    return base + FORMAT_SUFFIX[fmt]


WORKER = """
import os, sys, time, json
from searxng_sem_reranker._config import load_config
from searxng_sem_reranker import score_decisions

query = sys.argv[1]
docs = json.loads(sys.argv[2])
model = sys.argv[3]
fmt = sys.argv[4]
mode = sys.argv[5]
qtype = sys.argv[6]
url = sys.argv[7]

QUESTIONS = {
    "assertion": {"type": "assertion", "instructions": "Is this document relevant to the user query?", "criteria": [{"label": "yes"}, {"label": "no"}]},
    "choice": {"type": "choice", "instructions": "How relevant is this document to the query?", "criteria": [{"label": "highly relevant"}, {"label": "somewhat relevant"}, {"label": "not relevant"}]},
    "score": {"type": "score", "instructions": "Rate relevance 0-5.", "criteria": [{"label": "low"}, {"label": "high"}]},
}

settings = {"sem_reranker": {"decisions": {
    "enabled": True, "format": fmt, "url": url, "model": model,
    "api_key_env": "ROSETTA_PROD_KEY", "mode": mode, "top_k": 3,
    "timeout_ms": 30000, "score_question": "relevance",
    "questions": {"relevance": QUESTIONS[qtype]},
}}}
cfg = load_config(settings)
t0 = time.monotonic()
try:
    scores = score_decisions(query, docs, cfg)
    dt = time.monotonic() - t0
    print(json.dumps({"scores": scores, "dt": dt, "url": url}))
except Exception as e:
    dt = time.monotonic() - t0
    print(json.dumps({"error": str(e)[:600], "type": type(e).__name__, "dt": dt, "url": url}))
"""

import pathlib

worker_path = "/tmp/_live_worker.py"
pathlib.Path(worker_path).write_text(WORKER)
SRC = "/home/pding/projects/searxng-bm25-reranker/packages/sem_reranker/src"


def run_one(query, docs, model, fmt, mode, qtype):
    url = build_url(fmt)
    docs_json = json.dumps(docs)
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, worker_path, query, docs_json, model, fmt, mode, qtype, url],
        capture_output=True,
        text=True,
        timeout=40,
        env={**env, "PYTHONPATH": SRC + ":" + env.get("PYTHONPATH", "")},
        cwd="/tmp",
    )
    if result.returncode != 0:
        return {"error": (result.stderr or result.stdout)[:600], "dt": 0}
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": result.stdout[:600] + result.stderr[:300], "dt": 0}


def main():
    all_docs = {}
    for q in QUERIES:
        try:
            docs = fetch_results(q)
            print(f"[fetch] {q!r} -> {len(docs)} results")
            for d in docs[:2]:
                print(f"  - {d['title'][:80]}")
            all_docs[q] = docs
        except Exception as e:
            print(f"[fetch] {q!r} FAILED: {e}")

    # quick URL sanity check
    for fmt in FORMATS:
        print(f"[url] {fmt} -> {build_url(fmt)}")

    print("\n" + "=" * 80)
    for query, docs in all_docs.items():
        docs3 = docs[:3]
        print(f"\n### Query: {query!r} ({len(docs3)} docs) ###")
        for model in MODELS:
            for fmt in FORMATS:
                for mode in MODES:
                    for qtype in QUESTION_TYPES:
                        combo = f"{model}/{fmt}/{mode}/{qtype}"
                        r = run_one(query, docs3, model, fmt, mode, qtype)
                        if "error" in r:
                            print(
                                f"  {combo:50s} ERROR {r.get('type', '')}: {r['error'][:200]} ({r.get('dt', 0):.1f}s)"
                            )
                        else:
                            s = r["scores"]
                            s_str = ", ".join(
                                f"{x:.3f}" if isinstance(x, (int, float)) else "None"
                                for x in s
                            )
                            print(f"  {combo:50s} scores=[{s_str}] ({r['dt']:.1f}s)")


if __name__ == "__main__":
    main()
