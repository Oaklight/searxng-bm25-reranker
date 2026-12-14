# Changelog

## Unreleased

### Added
- **sem-reranker: decisions stage** — third optional reranking signal via llm-rosetta SystemOne (`drex-v2.0` at `console.nace.ai/v1/systemone`, `jev-preview` at `api.typesafe.ai/v1/systemone`) and OpenAI Decisions (`gpt-6-luna` at `api.openai.com/v1/decisions`), collected under `_rosetta/{embeddings,rerank,decisions}`. Supports `per_result` (one call per doc, `state=Query+Document`) and `multi_choice` (one batched call, `state=query` + expanded `q{idx}_{qid}`), three IR question types `assertion/choice/score` with `criteria`, `score_question` selector, `fusion.decision_weight` RRF fourth list, and `_DECISION_CACHE` dedup. Live verified on `searxng.example.invalid` + the llm-rosetta.
- **sem-reranker: provider response cap** — `httpclient 0.8.0`, `max_response_size=64 MiB` with `ResponseTooLargeError -> ProviderError` and 5-min disable, ported from llm-rosetta.

### Changed
- **sem-reranker: docs** — package READMEs now enumerate all 9 provider formats (embed 4 + rerank 3 + decisions 2), show real Jev upstream addresses/models, and document `_rosetta/` provenance.
- **Root READMEs**: badges split to multi-lines (bm25 / sem / rest), sem table row lists Embedding + cross-encoder + decisions.

## 0.4.0 / 0.2.0 — 2026-12-14
- **bm25-reranker 0.4.0 / sem-reranker 0.2.0** — harden provider parsing, add stress tests, release via PyPI/TestPyPI.

## 0.3.0 / 0.1.0
- Initial releases.

