# SearXNG BM25 Reranker

**English** | [中文](README_zh.md)

[![PyPI](https://img.shields.io/pypi/v/searxng-bm25-reranker?color=green)](https://pypi.org/project/searxng-bm25-reranker/)
[![TestPyPI](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Ftest.pypi.org%2Fpypi%2Fsearxng-bm25-reranker%2Fjson&query=%24.info.version&label=TestPyPI&color=blue&logo=pypi&logoColor=white)](https://test.pypi.org/project/searxng-bm25-reranker/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/Python-≥3.10-blue.svg)](https://www.python.org/)
[![SearXNG](https://img.shields.io/badge/SearXNG-plugin-orange.svg)](https://github.com/searxng/searxng)
[![Docker](https://img.shields.io/docker/pulls/oaklight/searxng?label=Docker%20pulls)](https://hub.docker.com/r/oaklight/searxng)

An external SearXNG plugin that reranks search results with BM25 text relevance.

This package is part of the [searxng-bm25-reranker monorepo](https://github.com/Oaklight/searxng-bm25-reranker). It installs and runs on its own, and can cooperate with [`sem_reranker`](https://github.com/Oaklight/searxng-bm25-reranker/tree/main/packages/sem_reranker) when both are enabled.

## Features

- BM25F multi-field weighting: title 2.0, content 1.0. Title matches count more.
- RRF fusion: combines BM25 scores with the original engine rankings.
- CJK tokenization: a built-in zero-dependency tokenizer (unigram + bigram) for Chinese characters and Japanese kana. No jieba needed.
- HTML-aware scoring: strips markup and decodes entities before tokenizing, so tag noise (`div`, `href`, `www`) never dilutes relevance.
- No external dependencies: the BM25 engine comes from [zerodep/sparse_search](https://github.com/Oaklight/zerodep); the rest is standard library.
- Standard SearXNG external plugin: install with pip or use the Docker image.

## How It Works

```
Search request → Engines return results → [post_search hook]
                                                ↓
                                   Build temporary BM25F index (title + content)
                                                ↓
                                   BM25 retrieval with original query
                                                ↓
                                   RRF fusion (engine ranking + BM25 ranking, k=20)
                                                ↓
                                   Rewrite positions to influence scoring → Reranked results
```

The plugin runs in the `post_search` phase, after the engines return their results and before SearXNG calculates final scores. It rewrites each result's `positions` list, which feeds the built-in `calculate_score()` formula (`weight / position`). Scores themselves stay unchanged.

## Installation

### Option 1: Pre-built Docker Image (Recommended)

Use the pre-built image from Docker Hub, which tracks `searxng/searxng:latest` with the plugin pre-installed:

```yaml
services:
  searxng:
    image: oaklight/searxng:latest
    restart: always
    ports:
      - "127.0.0.1:8080:8080"
    volumes:
      - ./searxng:/etc/searxng:rw
    environment:
      - SEARXNG_BASE_URL=https://search.example.com
```

### Option 2: Inline Build in Docker Compose

Build from the official SearXNG image with the plugin installed at compose time:

```yaml
services:
  searxng:
    build:
      dockerfile_inline: |
        FROM searxng/searxng:latest
        RUN /usr/local/searxng/.venv/bin/python3 -m ensurepip && \
            /usr/local/searxng/.venv/bin/python3 -m pip install --no-cache-dir searxng-bm25-reranker && \
            /usr/local/searxng/.venv/bin/python3 -m pip uninstall -y pip
    restart: always
    ports:
      - "127.0.0.1:8080:8080"
    volumes:
      - ./searxng:/etc/searxng:rw
    environment:
      - SEARXNG_BASE_URL=https://search.example.com
```

### Plugin Registration

For both options, register the plugin in `settings.yml`:

```yaml
plugins:
  searxng_bm25_reranker.SXNGPlugin:
    active: true
```

Then start or restart the container:

```bash
docker compose up -d
```

## Configuration

The plugin works out of the box with no additional configuration. Every value below can be
overridden per instance in `settings.yml` in a top-level block keyed by the plugin id.
Weights must be numbers `>= 0`; `rrf_k` must be a whole number `>= 1`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `title_weight` | `2.0` | BM25F weight for the title field |
| `content_weight` | `1.0` | BM25F weight for the content field |
| `url_weight` | `0.5` | BM25F weight for the host and path field |
| `rrf_k` | `20` | RRF fusion constant |
| `engine_weight` | `1.0` | Weight of the original engine ranking in the fusion |
| `bm25_weight` | `1.0` | Weight of the BM25 ranking in the fusion |

Fixed and not exposed: Okapi BM25 with `k1=1.5`, `b=0.75`, `delta=0`.

The `url` field indexes the host and path only. Scheme, query string, and fragment are
dropped, and percent escapes are decoded. A slug such as `/python/asyncio` can match
without adding tracking-parameter noise. Set `url_weight` to `0` to ignore URLs.

`rrf_k` defaults to 20 rather than the Cormack et al. value of 60 because that constant was
tuned on retrieval runs with thousands of candidates, while a SearXNG page holds roughly 30
results. At 60, the gap between rank 1 and rank 30 collapses to 1.48x and mutes the relevance
signal. A value far above 20 flattens the differences further and eventually reduces the
rerank to engine order.

```yaml
bm25_reranker:
  rrf_k: 10
  bm25_weight: 2.0
```

The block is top-level and keyed by the plugin id, following SearXNG's convention
for plugin-specific options (the in-tree hostnames plugin works the same way).
`PluginCfg` only carries `active`, so putting these keys under `plugins:`
makes SearXNG fail to start instead of falling back.

Raising `bm25_weight` lets text relevance outweigh the original engine order more aggressively;
raising `engine_weight` does the opposite.

### URL priority

`url_priority` multiplies the fused score of every result whose URL matches a
regular expression, so a domain can be pushed up or down without touching the
ranking code. A multiplier below `1.0` demotes, above `1.0` promotes, and `0.0`
sends the result to the bottom. Every matching pattern applies, so overlapping
entries compound.

The block goes at the **top level** of `settings.yml`, keyed by the plugin id.
It does not go under `plugins:`, which only accepts `active`:

```yaml
bm25_reranker:
  url_priority:
    '(.*\.)?arxiv\.org$': 1.5
    '(.*\.)?github\.com$': 1.2
    '(.*\.)?pinterest\.com$': 0.1
    '(.*\.)?facebook\.com$': 0.0

plugins:
  searxng_bm25_reranker.SXNGPlugin:
    active: true
```

An invalid regular expression or a multiplier that is not a number or is
negative is skipped with a log warning. A YAML boolean counts as "not a number",
so `false` skips the rule instead of turning it off. A typo leaves the result
without a multiplier; search still works.

Patterns use `re.search`, so an unanchored pattern matches anywhere in the URL,
including the query string. Anchor with `$` to match the whole domain, as in the
examples. The plugin reads this setting at load time, so changes need a
restart.

## Coordination with `sem_reranker`

SearXNG stores plugins in a set, so `post_search` order is not stable. Both
plugins rewrite `positions`, so exactly one plugin may do the work. Set the
coordinator explicitly:

```yaml
rerankers:
  coordinator: bm25_reranker
```

The coordinator computes BM25 and, when `sem_reranker` is active, its neural
scores. It fuses them with RRF and rewrites positions once. The other plugin
returns immediately. If the configured coordinator is not active, the active
plugin coordinates. If `sem_reranker` is not installed, BM25 runs alone.

## Semantic escalation gate

When this plugin is the coordinator, it can keep BM25 as the baseline and call
`sem_reranker` only when a cheap indicator says BM25 is weak:

```yaml
rerankers:
  coordinator: bm25_reranker
  escalate:
    enabled: true
    min_coverage: 0.5
    min_margin: 0.1
    min_scored: 2
    top_k: 10
```

The gate makes no network call and loads no model:

- `min_coverage`: best fraction of query tokens found in one of the top `top_k`
  BM25 results. Below this value, the gate opens.
- `min_margin`: `(top1 - top2) / top1` over BM25 scores. Below this value, the
  gate opens.
- `min_scored`: fewer BM25-scored results opens the gate.
- `top_k`: how many BM25 results to inspect for coverage.

Any one indicator can open the gate. With `enabled: false` (the default), the
gate always opens, so `sem_reranker` is called on every request when it is
active. Even when the gate opens, `sem_reranker.rerank.top_k` and
`rerank.max_chars` cap the request size, and the cache reuses repeated
query-document pairs. The gate applies only when `rerankers.coordinator: bm25_reranker`.

## Project Structure

This package lives in the `searxng-bm25-reranker` monorepo:

```
packages/bm25_reranker/
├── pyproject.toml
├── src/searxng_bm25_reranker/
│   ├── __init__.py          # Scoring core, lazy SXNGPlugin export, public helpers
│   ├── _plugin.py           # SXNGPlugin, post_search, rerank pipeline
│   ├── _settings.py         # Settings access and tuning defaults (SearXNG optional)
│   ├── _positions.py        # Position rewriting helpers
│   ├── _gate.py             # Escalation gate for the neural hybrid
│   ├── _tokenizer.py        # CJK-aware tokenizer (unigram + bigram)
│   └── _vendor/
│       └── sparse_search.py # BM25 engine from zerodep (vendored)
└── tests/
    ├── test_rerank.py
    ├── test_gate.py
    ├── test_stress_bm25.py
    ├── test_tokenizer.py
    └── test_url_priority.py
```

Run the tests from the repository root with `pytest`. The shared `conftest.py`
installs the SearXNG API stub because SearXNG is not a dependency. Run
`make stress` for the large-input and failure-path tests.

## Acknowledgements

- [SearXNG](https://github.com/searxng/searxng): privacy-respecting metasearch engine
- [zerodep/sparse_search](https://github.com/Oaklight/zerodep): zero-dependency BM25 full-text search engine

## License

[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0)
