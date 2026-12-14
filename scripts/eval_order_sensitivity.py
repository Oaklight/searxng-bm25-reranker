"""Eval harness: order sensitivity and combination of sem_reranker stages."""

import sys
import types

# Stub searx (same as conftest.py)
if "searx" not in sys.modules:
    from dataclasses import dataclass

    @dataclass
    class PluginCfg:
        active: bool = False

    class Plugin:
        def __init__(self, plg_cfg=None):
            if plg_cfg is not None:
                for k, v in vars(plg_cfg).items():
                    setattr(self, k, v)

    class PluginInfo:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    searx = types.ModuleType("searx")
    searx.settings = {}
    plugins = types.ModuleType("searx.plugins")
    plugins.Plugin = Plugin
    plugins.PluginInfo = PluginInfo
    plugins.PluginCfg = PluginCfg
    searx.plugins = plugins
    sys.modules["searx"] = searx
    sys.modules["searx.plugins"] = plugins

import logging
from unittest.mock import patch
import searxng_sem_reranker as sem
from searxng_sem_reranker._config import load_config
from searxng_sem_reranker._vendor.semantic_search import rrf, Result

logging.basicConfig(level=logging.WARNING)


def reset():
    import searx

    searx.settings.clear()
    sem._EMBED_CACHE = sem._RERANK_CACHE = sem._DECISION_CACHE = None
    sem._CACHE_SHAPE = None
    sem._DISABLED.clear()


def make_results(n=5):
    titles = ["a", "bb", "ccc", "dddd", "eeeee"]
    return [
        {
            "title": titles[i],
            "content": "",
            "url": f"https://t{i}.test",
            "positions": [1],
        }
        for i in range(n)
    ]


def fmt_scores(s):
    return [f"{x:.4f}" if x is not None else "None" for x in s]


# Fake providers
def fake_embed(stage, texts, *, query):
    return [[float(len(t)), 1.0] for t in texts]


def fake_rerank(stage, query, docs):
    # deterministic descending scores in candidate order
    return [0.9 - 0.35 * i for i, _ in enumerate(docs)]


def make_fake_decide(mapping):
    """mapping: title_len -> prob"""

    def fake_decide(stage, state, questions):
        # questions is dict qid->config (rosetta IR)
        # For per_result: state contains Document: <title>, questions are original qids
        # For multi_choice: state is query, questions are f"{idx}_{qid}"
        # We need to return {qid: answer} where answer type assertion with probability
        # Determine doc length either from state or from qid prefix
        out = {}
        for qid in questions:
            if "_" in qid and qid.split("_")[0].isdigit():
                # multi_choice: qid like "2_q0"
                idx = int(qid.split("_")[0])
                doc_len = [1, 2, 3, 4, 5][idx] if idx < 5 else 1
            else:
                # per_result: extract Document
                if "Document:" in state:
                    doc = state.split("Document:")[-1].strip()
                    doc_len = len(doc)
                else:
                    doc_len = 1
            prob = mapping.get(doc_len, 0.2)
            out[qid] = {"type": "assertion", "value": prob > 0.5, "probability": prob}
        return out

    return fake_decide


# Decision mapping: make it *anti-correlated* with embedding so interaction matters
# embedding: longer title => higher cos? Let's check: query "hello world" len 11
# cosine([11,1],[len,1]) -> longer => higher. So embed ranking is [4,3,2,1,0] (eeeee first)
# decisions: prob map we set to favor short docs: len1=>0.9, len2=>0.1 etc => doc0 wins
DECISION_MAP = {1: 0.9, 2: 0.1, 3: 0.8, 4: 0.2, 5: 0.3}


def cfg_for(
    embedding=False,
    rerank=False,
    decisions=False,
    dec_mode="per_result",
    dec_top_k=10,
    rerank_top_k=10,
    neural_weight=1.0,
    decision_weight=1.0,
):
    block = {}
    if embedding or rerank or decisions:
        block["embedding"] = {
            "enabled": embedding,
            "format": "openai",
            "api_key_env": "",
            "url": "https://example.test/embed",
            "model": "m",
            "max_chars": 4000,
        }
        block["rerank"] = {
            "enabled": rerank,
            "format": "jina",
            "api_key_env": "",
            "url": "https://example.test/rerank",
            "model": "m",
            "top_k": rerank_top_k,
            "max_chars": 4000,
        }
        block["decisions"] = {
            "enabled": decisions,
            "format": "systemone",
            "api_key_env": "",
            "url": "https://example.test/dec",
            "model": "m",
            "top_k": dec_top_k,
            "mode": dec_mode,
            "max_chars": 4000,
            "questions": {
                "q0": {
                    "type": "assertion",
                    "instructions": "Is relevant?",
                    "criteria": "relevant",
                }
            },
            "score_question": "q0",
        }
        block["fusion"] = {
            "rrf_k": 20,
            "engine_weight": 1.0,
            "bm25_weight": 1.0,
            "neural_weight": neural_weight,
            "decision_weight": decision_weight,
        }
    return load_config({"sem_reranker": block})


def run_scenario(name, cfg_kwargs, dec_map=DECISION_MAP):
    reset()
    results = make_results(5)
    query = "hello world"
    cfg = cfg_for(**cfg_kwargs)
    with (
        patch.object(sem, "embed_texts", side_effect=fake_embed),
        patch.object(sem, "rerank_documents", side_effect=fake_rerank),
        patch(
            "searxng_sem_reranker._providers.decide",
            side_effect=make_fake_decide(dec_map),
        ),
    ):
        neural = sem.score_neural(query, results, cfg)
        decision = sem.score_decisions(query, results, cfg)
        # Build RRF lists like _plugin._rerank does
        valid = [i for i, r in enumerate(results) if sem._text(r)]
        engine_rank = [
            Result(doc_id=str(i), score=1.0 / (rank + 1))
            for rank, i in enumerate(valid)
        ]
        lists = [engine_rank]
        weights = [cfg.fusion.engine_weight]
        has_neural = any(s is not None for s in neural)
        has_dec = decision is not None and any(s is not None for s in decision)
        if has_neural:
            lists.append(
                [
                    Result(doc_id=str(i), score=float(neural[i]))
                    for i in sem.rank_by_score(neural)
                ]
            )
            weights.append(cfg.fusion.neural_weight)
        if has_dec:
            lists.append(
                [
                    Result(doc_id=str(i), score=float(decision[i]))
                    for i in sem.rank_by_score(decision)
                ]
            )
            weights.append(cfg.fusion.decision_weight)
        fused = rrf(*lists, k=cfg.fusion.rrf_k, weights=weights)
        fused_sorted = sorted(fused, key=lambda x: (-x.score, int(x.doc_id)))
    return neural, decision, fused_sorted


# === Run all scenarios ===
print("=" * 80)
print("SCENARIOS: RRF-fused ranking")
print("=" * 80)
scenarios = [
    ("a) embedding only", dict(embedding=True)),
    ("b) rerank only (top_k=10)", dict(rerank=True, rerank_top_k=10)),
    ("c) decisions only per_result", dict(decisions=True, dec_mode="per_result")),
    ("d) decisions only multi_choice", dict(decisions=True, dec_mode="multi_choice")),
    ("e) embed+rerank cascade", dict(embedding=True, rerank=True, rerank_top_k=10)),
    (
        "f) embed+decisions per_result",
        dict(embedding=True, decisions=True, dec_mode="per_result"),
    ),
    ("g) rerank+decisions", dict(rerank=True, decisions=True)),
    (
        "h) all three (embed+rerank+dec)",
        dict(embedding=True, rerank=True, decisions=True),
    ),
]
for name, kw in scenarios:
    neural, dec, fused = run_scenario(name, kw)
    order = [r.doc_id for r in fused]
    scores = [f"{r.score:.4f}" for r in fused]
    print(f"\n{name}")
    print(f"  neural:   {fmt_scores(neural)}  rank:{sem.rank_by_score(neural)}")
    print(
        f"  decision: {fmt_scores(dec) if dec else 'N/A'}  rank:{sem.rank_by_score(dec) if dec and any(x is not None for x in dec) else []}"
    )
    print(f"  fused order: {order}  scores: {scores}")

# === Cascade vs filtering ===
print("\n" + "=" * 80)
print("CASCADE: embed influences rerank candidate selection (top_k)")
print("=" * 80)
# With top_k=2, rerank only sees top 2 by embed ranking; decisions currently sees first top_k by input order NOT by neural
for rk in [2, 3, 10]:
    neural, dec, fused = run_scenario(
        f"embed+rerank top_k={rk}", dict(embedding=True, rerank=True, rerank_top_k=rk)
    )
    print(
        f"top_k={rk} fused order: {[r.doc_id for r in fused]}  neural={fmt_scores(neural)}"
    )
print(
    "\nNote: score_neural cascade is embed->rerank (candidates=rank_by_score(embed)[:top_k])."
)
print(
    "score_decisions candidates are [i for i in range(n) if text][:top_k] (input order, NOT neural-ranked)."
)
print(
    "Proposed variant: candidates = rank_by_score(neural_scores)[:top_k] would make decisions see neural-top docs."
)

# Demonstrate the difference
print("\n--- Candidate filtering interaction (top_k=2 on 5 docs) ---")
reset()
results = make_results(5)
query = "hello world"
# Current: decisions top_k=2 takes doc 0,1 (input order); Variant: would take neural top 2 (docs 4,3 if embed enabled)
# Show rerank already does this: with embed, rerank candidates = neural-ranked top2
cfg = cfg_for(embedding=True, rerank=True, rerank_top_k=2)
with (
    patch.object(sem, "embed_texts", side_effect=fake_embed),
    patch.object(sem, "rerank_documents", side_effect=fake_rerank),
):
    neural = sem.score_neural(query, results, cfg)
    print(
        f"Current rerank picks candidates by embed rank: neural={fmt_scores(neural)} rank={sem.rank_by_score(neural)} top2={[sem.rank_by_score(neural)[:2]]}"
    )
    # decisions current
    cfg2 = cfg_for(decisions=True, dec_mode="per_result", dec_top_k=2)
    with patch(
        "searxng_sem_reranker._providers.decide",
        side_effect=make_fake_decide(DECISION_MAP),
    ):
        sem._DECISION_CACHE = None
        sem._CACHE_SHAPE = None
        sem._EMBED_CACHE = sem._RERANK_CACHE = None
        dec = sem.score_decisions(query, results, cfg2)
        print(
            f"Current decisions picks input-order top2 => scored indices: {[i for i, s in enumerate(dec) if s is not None]} dec={fmt_scores(dec)}"
        )
        print(
            f"Variant (neural-ranked top2) would score indices {sem.rank_by_score(neural)[:2]} instead => different fused order when neural and decisions disagree."
        )

# === RRF commutativity ===
print("\n" + "=" * 80)
print("RRF commutativity (permutation of lists)")
print("=" * 80)
lists_demo = [
    [
        Result(doc_id="0", score=0.9),
        Result(doc_id="1", score=0.5),
        Result(doc_id="2", score=0.1),
    ],
    [
        Result(doc_id="2", score=0.9),
        Result(doc_id="0", score=0.5),
        Result(doc_id="1", score=0.1),
    ],
]
weights = [1.0, 2.0]
base = rrf(lists_demo[0], lists_demo[1], k=20, weights=weights)
perm = rrf(lists_demo[1], lists_demo[0], k=20, weights=[weights[1], weights[0]])
print(
    f"lists [A,B] weights {weights} => {[(r.doc_id, round(r.score, 4)) for r in sorted(base, key=lambda x: -x.score)]}"
)
print(
    f"lists [B,A] weights {[weights[1], weights[0]]} => {[(r.doc_id, round(r.score, 4)) for r in sorted(perm, key=lambda x: -x.score)]}"
)
print("Same fused scores when lists+weights permuted together => commutative.")
# Without permuting weights, order matters only via weight assignment
same_w = rrf(lists_demo[0], lists_demo[1], k=20, weights=weights)
swapped_lists_same_w = rrf(lists_demo[1], lists_demo[0], k=20, weights=weights)
print(
    f"Swapping lists but NOT weights => {[(r.doc_id, round(r.score, 4)) for r in sorted(swapped_lists_same_w, key=lambda x: -x.score)]} (different!)"
)
print(
    "So RRF is commutative up to (list,weight) pairing; the plugin's assignment neural_weight vs decision_weight is what matters, not argument order."
)

# === Full plugin fusion with all three as independent RRF lists ===
print("\n" + "=" * 80)
print(
    "SUMMARY: embed+rerank are NOT independent in RRF — they are collapsed into one 'neural' list via cascade."
)
print(
    "decisions is an independent RRF list. So 'all three' is actually 3 RRF lists: engine, neural(=embed→rerank), decision."
)
print(
    "If decisions candidate selection were changed to be neural-ranked, it would create a second cascade edge."
)
print("=" * 80)
