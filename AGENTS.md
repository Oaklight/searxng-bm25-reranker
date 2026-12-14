# AGENTS.md — searxng-bm25-reranker

> Context file for AI coding assistants. Symlinked as `CLAUDE.md`.

## What this is

Monorepo hosting two SearXNG reranking plugins. Both are zero-dependency
(stdlib only; third-party code is vendored via [zerodep](https://github.com/Oaklight/zerodep)):

| Package | Distribution | Plugin id | Purpose |
| --- | --- | --- | --- |
| `packages/bm25_reranker` | `searxng-bm25-reranker` | `bm25_reranker` | BM25F text relevance + RRF fusion with engine order |
| `packages/sem_reranker` | `searxng-sem-reranker` | `sem_reranker` | Embedding / cross-encoder / decisions (SystemOne, OpenAI Decisions) |

License: AGPL-3.0-or-later. Both packages work standalone; when both are
installed they coordinate through a small optional protocol (see below).

## Hard rules

- **No new runtime dependencies without checking zerodep first.** When you find
  yourself reaching for a third-party library, check whether the
  [zerodep](https://github.com/Oaklight/zerodep) catalog already ships an
  equivalent single-file module (`zerodep search <term>`, `zerodep list`,
  `zerodep info <module>`). If it does, vendor it with `zerodep add` and commit
  the updated `zerodep.lock.json`. Adding a real PyPI dependency is the
  exception, not the rule — raise it with the maintainer first. Never
  hand-edit files under `_vendor/`.
- **SearXNG is not a dependency.** Both packages must import cleanly without
  `searx` installed. Keep all `searx` imports lazy (function-level) or inside
  `_plugin.py`. `SXNGPlugin` is exposed via a module-level `__getattr__`;
  never import it at package top level.
- **Keep the BM25↔Sem coupling optional.** `sem_reranker` may import
  `searxng_bm25_reranker` only lazily, behind `ImportError` guards, and only
  to reuse its scoring when a combined ranking is requested. Each package must
  work alone.
- **EN/ZH docs stay in sync.** `README_en.md` and `README_zh.md` (repo root and
  both packages) are mirrors — update both in the same commit. Package READMEs
  and the root READMEs describe the same project; keep them consistent.
- **Wire formats come from llm-rosetta.** `sem_reranker/_rosetta/` ports the
  payload shapes; do not invent or tweak them ad hoc. Check its README for
  provenance and sync notes before changing a format.
- GitHub-facing text (commits, PRs, issues, reviews) is in English. Commit
  style is `type(scope): summary` (e.g. `feat(sem-reranker): ...`). No AI
  co-author trailers.
- Do not publish releases or tags without the maintainer's explicit go-ahead.

## Layout

```
packages/bm25_reranker/    # BM25 plugin
  src/searxng_bm25_reranker/
    __init__.py            # scoring core (score_results, rank_*), lazy plugin export
    _plugin.py             # SXNGPlugin; the only module importing searx eagerly
    _settings.py           # settings access; searx imported lazily, safe defaults
    _positions.py          # rewriting of result `positions` for SearXNG
    _gate.py               # escalation gate (when to call the neural ranker)
    _tokenizer.py          # CJK-aware tokenizer
    _vendor/               # zerodep modules (sparse_search)
packages/sem_reranker/     # semantic plugin
  src/searxng_sem_reranker/
    __init__.py            # scoring core (score_neural, score_decisions, ...)
    _plugin.py             # SXNGPlugin
    _config.py             # per-stage config (embedding / rerank / decisions)
    _providers.py          # HTTP transport + provider dispatch
    _rosetta/              # wire formats ported from llm-rosetta (provenance inside)
    _coop.py               # coordinator election when both plugins are active
    _positions.py          # same rewrite as bm25 (duplicated on purpose)
    _vendor/               # zerodep modules (httpclient, cache, semantic_search, ...)
docker/                    # Dockerfile + example settings; builds oaklight/searxng
scripts/                   # live evaluation scripts (hit real providers)
```

Two `rewrite_positions` copies exist on purpose; sync them manually if ever
changed — they must not import each other across packages.

## Architecture notes

- SearXNG hands plugins `post_search` with a set of plugins of unknown order;
  both plugins write into `positions`, so exactly one coordinator does the work.
  If both are active, `sem_reranker` wins unless `rerankers.coordinator` says
  otherwise. The coordinator fuses engine order + BM25 + neural scores with
  RRF and rewrites `positions` once.
- Only `positions` and `priority` survive `ResultContainer.close()`, which is
  why ranking is expressed as position rewrites, not score mutation.
- `searx.settings` is the live settings dict; read it lazily and treat
  missing/malformed blocks as defaults. Plugin-specific tunables live in a
  top-level block keyed by plugin id (e.g. `bm25_reranker: { rrf_k: 10 }`),
  never under `plugins:` (that mapping only carries `active`).
- Failure posture: a broken provider or one bad stage degrades to
  engine order, never breaks the search. Keep it that way.

## Build, test, lint

```bash
make test     # offline suite (default; live/stress markers off)
make stress   # large/adversarial inputs
make live     # hits real provider APIs; needs keys in env
make lint     # ruff + complexipy + ty
make vendor   # zerodep update --all for every package
```

- `pytest` from the repo root; the root `conftest.py` installs a minimal
  `searx` stub so plugin tests can import SearXNG-facing code.
- CI (GitHub Actions): `lint-and-test`, `packaging`, `docker.yml` on pushes to
  `main` that touch `packages/**` or `docker/**` — **a direct push to main
  publishes `oaklight/searxng:latest{,_bm25,_sem}` to Docker Hub.**
- Pre-commit runs ruff (E,F,UP,C901; line length free), ruff-format,
  `ty`, and complexipy (max 15). Keep functions small enough to pass.

## Versioning & release

- Version lives in `__init__.__version__` per package (`tool.setuptools.dynamic`).
- Releases are manual (`workflow_dispatch`, `release.yml`): bump the version,
  tag, build, publish to PyPI (production/TestPyPI as chosen). Do not invent a
  release process; read `release.yml` first.
- `zerodep-update.yml` opens automated PRs for vendored-module updates; review
  them like any other PR.

## Repo hygiene

- Work on a branch; PRs into `main`. `main` is rebase-merged.
- Don't commit build artifacts (`dist/`, `.pytest_cache`, etc. — see .gitignore).
- Local `settings.yml` / secrets must never be committed.
