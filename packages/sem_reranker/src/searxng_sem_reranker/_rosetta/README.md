# `_rosetta/` — Wire-format provenance

All payload shapes in this directory are ported from [llm-rosetta](https://github.com/Oaklight/llm-rosetta).

| File | Upstream source | Family | Description |
| --- | --- | --- | --- |
| `embeddings.py` | [`llm_rosetta/adapters/embeddings.py`](https://github.com/Oaklight/llm-rosetta/blob/main/src/llm_rosetta/adapters/embeddings.py) | embeddings | OpenAI / Cohere / Jina / Voyage embedding request & response parsing |
| `rerank.py` | [`llm_rosetta/adapters/rerank.py`](https://github.com/Oaklight/llm-rosetta/blob/main/src/llm_rosetta/adapters/rerank.py) | rerank | Jina / Cohere / Voyage rerank request & response parsing |
| `decisions.py` | [`llm_rosetta/adapters/decisions.py`](https://github.com/Oaklight/llm-rosetta/blob/main/src/llm_rosetta/adapters/decisions.py) | decisions | SystemOne & OpenAI Decisions (`per_result` / `multi_choice`) |

Each file header records the upstream commit hash and sync date from which it was ported.

## Sync notes

To update a wire format:

1. Diff the upstream file in llm-rosetta against the local copy.
2. Re-port the relevant adapter (request builder + response parser).
3. Bump the provenance comment at the top of the file (commit + date).
4. Update this README if the file list changes.

## Related

- [llm-rosetta gateway](https://github.com/Oaklight/llm-rosetta) — self-hosted gateway that speaks the same shapes; point `sem_reranker.*.url` at it.
- [zerodep](https://github.com/Oaklight/zerodep) — HTTP / cache / retry / cosine / RRF vendored modules used alongside these adapters.
