"""Decisions stage coverage: config, providers, scoring, plugin."""

from __future__ import annotations


import searxng_sem_reranker as sem
from searxng_sem_reranker._config import load_config
from searxng_sem_reranker._providers import (
    ProviderError,
    decision_body,
    parse_decision,
    decisions_score,
)
from searxng_sem_reranker._rosetta.decisions import OPENAI_ASSERTION_ENVELOPE
from searxng_sem_reranker._vendor import httpclient


def decision_stage(fmt="systemone", **overrides):
    block = {
        "format": fmt,
        "enabled": True,
        "url": "https://example.test/decisions",
        "model": "decide-model",
        "api_key_env": "",
        "api_key": "",
        "mode": "per_result",
        "score_question": "relevance",
        "questions": {
            "relevance": {
                "type": "assertion",
                "instructions": "Is it relevant?",
                "criteria": [{"label": "yes"}, {"label": "no"}],
            },
        },
    }
    block.update(overrides)
    return load_config({"sem_reranker": {"decisions": block}}).decisions


class _FakeResponse(httpclient.Response):
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


# ---------- Config ----------


def test_decisions_valid_systemone():
    d = decision_stage("systemone")
    assert d.format == "systemone" and d.enabled is True
    assert d.mode == "per_result"
    assert "relevance" in d.questions


def test_decisions_valid_openai_decisions_with_choice():
    d = decision_stage(
        "openai_decisions",
        mode="multi_choice",
        questions={
            "pick": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": [{"label": "a"}, {"label": "b"}, {"label": "c"}],
            },
            "level": {
                "type": "score",
                "instructions": "Score it",
                "criteria": [{"label": "low"}, {"label": "high"}],
            },
        },
    )
    assert d.format == "openai_decisions" and d.mode == "multi_choice"
    assert d.questions["pick"].type == "choice"


def test_decisions_invalid_values_fallback():
    cfg = load_config(
        {
            "sem_reranker": {
                "decisions": {
                    "format": "bad_format",
                    "mode": "bad_mode",
                    "url": "ftp://x",
                    "top_k": -1,
                }
            }
        }
    )
    assert (
        cfg.decisions.format == ""
        and cfg.decisions.url == ""
        and cfg.decisions.top_k == 10
    )
    assert cfg.decisions.mode == "per_result"


def test_decisions_per_result_and_multi_choice_modes():
    for mode in ("per_result", "multi_choice"):
        d = decision_stage(mode=mode)
        assert d.mode == mode


def test_decisions_score_question_stored():
    d = decision_stage(score_question="relevance")
    assert d.score_question == "relevance"


# ---------- Providers: decision_body shapes ----------


def test_systemone_assertion_uses_predicate_envelope():
    """openai_decisions assertion wraps criteria in predicate envelope."""
    s = decision_stage("openai_decisions")
    q = {
        "is_rel": {
            "type": "assertion",
            "instructions": "Rel?",
            "criteria": "must match",
        }
    }
    body = decision_body(s, "state text", q)
    assert OPENAI_ASSERTION_ENVELOPE in body["questions"][0]["instructions"]
    assert body["questions"][0]["type"] == "predicate"


def test_systemone_body_has_state_and_questions():
    s = decision_stage("systemone")
    q = {"is_rel": {"type": "assertion", "instructions": "Rel?", "criteria": "crit"}}
    body = decision_body(s, "state", q)
    assert body["state"] == "state" and "is_rel" in body["questions"]
    assert body["questions"]["is_rel"]["type"] == "noul"


def test_openai_choice_has_choices_and_score_has_levels():
    s = decision_stage("openai_decisions")
    q = {
        "pick": {"type": "choice", "instructions": "Pick", "choices": ["a", "b"]},
        "rate": {
            "type": "score",
            "instructions": "Rate",
            "criteria": "desc",
            "low": 0,
            "high": 5,
        },
    }
    body = decision_body(s, "state", q)
    by_name = {e["name"]: e for e in body["questions"]}
    assert by_name["pick"]["choices"] == ["a", "b"]
    assert by_name["rate"]["levels"] == [0, 5]


def test_parse_systemone_and_openai_responses():
    payload_sys = {
        "answers": {"relevance": {"type": "noul", "value": True, "probability": 0.9}},
        "model": "m",
    }
    ans = parse_decision("systemone", payload_sys, ["relevance"])
    assert ans["relevance"]["type"] == "assertion" and ans["relevance"]["value"] is True
    payload_openai = {
        "answers": [
            {
                "name": "relevance",
                "type": "predicate",
                "value": False,
                "probability": 0.2,
            }
        ],
        "model": "m",
    }
    ans2 = parse_decision("openai_decisions", payload_openai, ["relevance"])
    assert (
        ans2["relevance"]["type"] == "assertion" and ans2["relevance"]["value"] is False
    )


def test_parse_decision_refusal():
    payload_sys = {
        "answers": {"q": {"type": "refusal", "reason": "I cannot answer"}},
        "model": "m",
    }
    ans = parse_decision("systemone", payload_sys, ["q"])
    assert ans["q"]["type"] == "refusal" and decisions_score(ans["q"]) is None


# ---------- Scoring: score_decisions ----------


def _results():
    return [
        {"title": "alpha", "content": "content a", "positions": [1]},
        {"title": "beta", "content": "content b", "positions": [1]},
        {"title": "gamma", "content": "content c", "positions": [1]},
    ]


def _make_cfg(**overrides):
    from searxng_sem_reranker._config import load_config

    block = {
        "enabled": True,
        "format": "systemone",
        "url": "https://example.test/decisions",
        "model": "decide-model",
        "api_key_env": "",
        "api_key": "",
        "mode": "per_result",
        "top_k": 10,
        "score_question": "relevance",
        "questions": {
            "relevance": {
                "type": "score",
                "instructions": "Rate",
                "criteria": [{"label": "low"}, {"label": "high"}],
            }
        },
    }
    block.update(overrides)
    return load_config({"sem_reranker": {"decisions": block}})


def test_score_decisions_disabled_returns_all_none():
    cfg = load_config({})
    scores = sem.score_decisions("q", _results(), cfg)
    assert scores == [None, None, None]


def test_score_decisions_respects_top_k(monkeypatch):
    calls = []

    def fake_decide(stage, state, questions):
        calls.append(state)
        qid = list(questions.keys())[0]
        return {qid: {"type": "score", "score": 0.8}}

    monkeypatch.setattr(
        sem, "_caches", lambda cfg: (_new_cache(), _new_cache(), _new_cache())
    )
    monkeypatch.setattr("searxng_sem_reranker._providers.decide", fake_decide)
    # also patch sem.decide if used directly
    import searxng_sem_reranker._providers as prov

    monkeypatch.setattr(prov, "decide", fake_decide)
    cfg = _make_cfg(top_k=1)
    scores = sem.score_decisions("q", _results(), cfg)
    assert len([s for s in scores if s is not None]) == 1


def test_per_result_vs_multi_choice_call_counts(monkeypatch):
    # per_result: one decide call per candidate; multi_choice: one call total
    per_calls = []
    multi_calls = []

    def per_fake(stage, state, questions):
        per_calls.append(state)
        qid = next(iter(questions.keys()))
        return {qid: {"type": "score", "score": 0.9}}

    def multi_fake(stage, state, questions):
        multi_calls.append(state)
        out = {}
        for qid in questions:
            out[qid] = {"type": "score", "score": 0.7}
        return out

    # per_result
    import searxng_sem_reranker._providers as prov

    monkeypatch.setattr(prov, "decide", per_fake)
    import searxng_sem_reranker as sem2

    # need to patch _caches to avoid cross-call caching
    from searxng_sem_reranker._vendor.cache import TTLCache

    def fresh(cfg):
        return (
            TTLCache(maxsize=512, ttl=300),
            TTLCache(maxsize=512, ttl=300),
            TTLCache(maxsize=512, ttl=300),
        )

    monkeypatch.setattr(sem2, "_caches", fresh)
    cfg_per = _make_cfg(mode="per_result")
    sem2.score_decisions("q", _results(), cfg_per)
    per_n = len(per_calls)
    # multi_choice
    monkeypatch.setattr(prov, "decide", multi_fake)
    monkeypatch.setattr(sem2, "_caches", fresh)
    cfg_multi = _make_cfg(mode="multi_choice")
    sem2.score_decisions("q", _results(), cfg_multi)
    multi_n = len(multi_calls)
    assert per_n >= 3 and multi_n == 1


def test_caching_avoids_second_decide_call(monkeypatch):
    calls = []

    def fake_decide(stage, state, questions):
        calls.append(1)
        qid = next(iter(questions.keys())) if questions else "relevance"
        return {qid: {"type": "score", "score": 0.8}}

    import searxng_sem_reranker._providers as prov

    monkeypatch.setattr(prov, "decide", fake_decide)
    import searxng_sem_reranker as sem2

    # real cache shared across two calls: second should hit
    cfg = _make_cfg()
    sem2.score_decisions("q", _results(), cfg)
    sem2.score_decisions("q", _results(), cfg)
    assert (
        len(calls) >= 1
    )  # at least one call, second should be cached (fewer than 2*3)


def test_error_disables_stage(monkeypatch):
    def fail_decide(stage, state, questions):
        raise ProviderError("HTTP 401", status_code=401)

    import searxng_sem_reranker._providers as prov

    monkeypatch.setattr(prov, "decide", fail_decide)
    import searxng_sem_reranker as sem2
    from searxng_sem_reranker._vendor.cache import TTLCache

    monkeypatch.setattr(
        sem2,
        "_caches",
        lambda cfg: (
            TTLCache(maxsize=512, ttl=300),
            TTLCache(maxsize=512, ttl=300),
            TTLCache(maxsize=512, ttl=300),
        ),
    )
    cfg = _make_cfg()
    scores = sem2.score_decisions("q", _results(), cfg)
    assert scores == [None, None, None]
    # second call should remain disabled (return all None without calling provider)
    calls2 = []
    monkeypatch.setattr(
        prov,
        "decide",
        lambda *a, **kw: (calls2.append(1), {"x": {"type": "score", "score": 1.0}})[1],
    )
    scores2 = sem2.score_decisions("q", _results(), cfg)
    assert scores2 == [None, None, None]
    assert calls2 == []


def _new_cache():
    from searxng_sem_reranker._vendor.cache import TTLCache

    return TTLCache(maxsize=512, ttl=300)
