"""Decision wire formats — ported from llm-rosetta.

Attribution: Oaklight/llm-rosetta (https://github.com/Oaklight/llm-rosetta)
  IR model:      llm_rosetta/ir/model/decision.py
  SystemOne:     llm_rosetta/converters/decisions/systemone.py
  OpenAI Decisions (gpt-6-luna, POST /v1/decisions):
                 llm_rosetta/converters/decisions/openai.py
  Catalog:       formats/catalog.py

Text-search note: image inputs are not used here; the structure is kept for
fidelity but no image handling is performed.
"""

from __future__ import annotations

import json
import typing as t


DECISION_FORMATS: frozenset[str] = frozenset({"systemone", "openai_decisions"})

# ---------------------------------------------------------------------------
# Decision IR — ported from llm_rosetta/ir/model/decision.py
# ---------------------------------------------------------------------------


# Question types
class AssertionQuestion(t.TypedDict, total=False):
    type: t.Required[str]  # "assertion"
    instructions: str
    criteria: str


class ChoiceQuestion(t.TypedDict, total=False):
    type: t.Required[str]  # "choice"
    instructions: str
    choices: list[str]


class ScoreQuestion(t.TypedDict, total=False):
    type: t.Required[str]  # "score"
    instructions: str
    low: float
    high: float
    criteria: str


DecisionQuestion = AssertionQuestion | ChoiceQuestion | ScoreQuestion  # type: ignore[assignment]
DecisionEntry = t.Any  # alias for a single DecisionQuestion value


# Answer types
class AssertionAnswer(t.TypedDict, total=False):
    type: t.Required[str]  # "assertion"
    value: bool
    probability: float
    reasoning: str


class ChoiceAnswer(t.TypedDict, total=False):
    type: t.Required[str]  # "choice"
    choice: str
    confidence: float
    probabilities: dict[str, float]
    reasoning: str


class ScoreAnswer(t.TypedDict, total=False):
    type: t.Required[str]  # "score"
    score: float
    confidence: float
    reasoning: str


class RefusalAnswer(t.TypedDict, total=False):
    type: t.Required[str]  # "refusal"
    reason: str


DecisionAnswer = AssertionAnswer | ChoiceAnswer | ScoreAnswer | RefusalAnswer  # type: ignore[assignment]


class IRDecisionRequest(t.TypedDict, total=False):
    model: str
    state: str
    questions: dict[str, DecisionQuestion]


class IRDecisionResponse(t.TypedDict, total=False):
    model: str
    answers: dict[str, DecisionAnswer]
    usage: dict[str, t.Any]


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

# ported from llm_rosetta/converters/decisions/systemone.py
SYSTEMONE_IR_TO_WIRE_TYPE: dict[str, str] = {
    "assertion": "noul",
    "choice": "choice",
    "score": "score",
}
SYSTEMONE_WIRE_TO_IR_TYPE: dict[str, str] = {
    v: k for k, v in SYSTEMONE_IR_TO_WIRE_TYPE.items()
}

# ported from llm_rosetta/converters/decisions/openai.py
OPENAI_ASSERTION_ENVELOPE = "<<<rosetta:assertion>>>"
OPENAI_IR_TO_WIRE_TYPE: dict[str, str] = {
    "assertion": "predicate",
    "choice": "choice",
    "score": "score",
}


from .embeddings import ProviderError  # canonical — single class for isinstance checks


# ---------------------------------------------------------------------------
# Request builders
# ---------------------------------------------------------------------------


def decision_body(
    stage: t.Any, state: str, questions: dict[str, DecisionQuestion]
) -> dict:
    """Build a decision request body for ``stage.format``."""
    fmt = stage.format
    if fmt == "systemone":
        return _systemone_body(stage, state, questions)
    if fmt == "openai_decisions":
        return _openai_decisions_body(stage, state, questions)
    raise ProviderError(f"unknown decision format: {fmt}")


def _systemone_body(
    stage: t.Any, state: str, questions: dict[str, DecisionQuestion]
) -> dict:
    """Request shape {model, state, questions: {qid: {type, instructions, criteria}}}.

    Ported from llm_rosetta/converters/decisions/systemone.py
    """
    wire_questions: dict[str, t.Any] = {}
    for qid, q in questions.items():
        qtype = q.get("type", "")
        wire_type = SYSTEMONE_IR_TO_WIRE_TYPE.get(qtype, qtype)
        entry: dict[str, t.Any] = {"type": wire_type}
        if "instructions" in q:
            entry["instructions"] = q["instructions"]
        # criteria shapes per systemone.py
        if qtype == "assertion":
            if "criteria" in q:
                entry["criteria"] = q["criteria"]
        elif qtype == "choice":
            if "choices" in q:
                entry["criteria"] = {"choices": q["choices"]}
            elif "criteria" in q:
                entry["criteria"] = q["criteria"]
        elif qtype == "score":
            criteria: dict[str, t.Any] = {}
            if "criteria" in q:
                criteria["description"] = q["criteria"]
            if "low" in q:
                criteria["low"] = q["low"]
            if "high" in q:
                criteria["high"] = q["high"]
            if criteria:
                entry["criteria"] = criteria
        wire_questions[qid] = entry

    body: dict[str, t.Any] = {
        "model": stage.model,
        "state": state,
        "questions": wire_questions,
    }
    # images array handling — simplified: text search has no images
    return body


def _openai_decisions_body(
    stage: t.Any, state: str, questions: dict[str, DecisionQuestion]
) -> dict:
    """Request shape {model, input, questions: [{name, type, instructions, choices/levels}]}.

    Ported from llm_rosetta/converters/decisions/openai.py
    """
    wire_questions: list[dict[str, t.Any]] = []
    for qid, q in questions.items():
        qtype = q.get("type", "")
        wire_type = OPENAI_IR_TO_WIRE_TYPE.get(qtype, qtype)
        entry: dict[str, t.Any] = {"name": qid, "type": wire_type}
        if "instructions" in q:
            entry["instructions"] = q["instructions"]
        if qtype == "assertion":
            entry["instructions"] = _encode_assertion(
                q.get("instructions", ""), q.get("criteria", "")
            )  # type: ignore[arg-type]
        elif qtype == "choice":
            if "choices" in q:
                ch = q["choices"]
                # ch may be list of strings or dicts; normalize to strings
                if ch and isinstance(ch[0], dict):
                    entry["choices"] = [
                        str(c.get("label") or c.get("value") or c.get("name") or c)
                        for c in ch
                    ]
                else:
                    entry["choices"] = [str(c) for c in ch]
            elif "criteria" in q:
                crit = q["criteria"]
                if isinstance(crit, list):
                    entry["choices"] = [
                        str(c.get("label") if isinstance(c, dict) else c) for c in crit
                    ]
                elif isinstance(crit, str):
                    entry["choices"] = [crit]
        elif qtype == "score":
            # gateway expects levels as numeric range or list
            if "low" in q and "high" in q:
                entry["levels"] = [q["low"], q["high"]]
            elif "criteria" in q:
                crit = q["criteria"]
                if isinstance(crit, str):
                    entry["criteria"] = crit
                elif isinstance(crit, list):
                    entry["criteria"] = "; ".join(
                        str(c.get("label") if isinstance(c, dict) else c) for c in crit
                    )
            if "criteria" in q and isinstance(q["criteria"], str):
                entry["criteria"] = q["criteria"]
        wire_questions.append(entry)

    return {
        "model": stage.model,
        "input": state,
        "questions": wire_questions,
    }


# ported from llm_rosetta/converters/decisions/openai.py _encode_assertion/_decode_assertion
def _encode_assertion(instructions: str, criteria: str) -> str:
    """Wrap assertion instructions+criteria in the predicate envelope."""
    payload = json.dumps(
        {"instructions": instructions, "criteria": criteria}, ensure_ascii=False
    )
    return f"{OPENAI_ASSERTION_ENVELOPE}{payload}{OPENAI_ASSERTION_ENVELOPE}"


def _decode_assertion(envelope: str) -> tuple[str, str]:
    """Unwrap predicate envelope back to (instructions, criteria)."""
    inner = envelope
    if inner.startswith(OPENAI_ASSERTION_ENVELOPE):
        inner = inner[len(OPENAI_ASSERTION_ENVELOPE) :]
    if inner.endswith(OPENAI_ASSERTION_ENVELOPE):
        inner = inner[: -len(OPENAI_ASSERTION_ENVELOPE)]
    try:
        obj = json.loads(inner)
        return obj.get("instructions", ""), obj.get("criteria", "")
    except (json.JSONDecodeError, AttributeError):
        return inner, ""


# ---------------------------------------------------------------------------
# Response parsers
# ---------------------------------------------------------------------------


def parse_decision(
    fmt: str, payload: t.Mapping[str, t.Any], question_ids: list[str]
) -> dict[str, DecisionAnswer]:
    """Parse a decision response into IR answers keyed by question id."""
    if fmt == "systemone":
        return _parse_systemone(payload, question_ids)
    if fmt == "openai_decisions":
        return _parse_openai_decisions(payload, question_ids)
    raise ProviderError(f"unknown decision format: {fmt}")


def _parse_systemone(
    payload: t.Mapping[str, t.Any], question_ids: list[str]
) -> dict[str, DecisionAnswer]:
    """Response shape {model, answers: {qid: answer}, usage}.

    Ported from llm_rosetta/converters/decisions/systemone.py
    Score answers include legend handling.
    """
    answers_raw = payload.get("answers")
    if not isinstance(answers_raw, dict):
        raise ProviderError("decision response has no answers mapping")
    result: dict[str, DecisionAnswer] = {}
    for qid in question_ids:
        raw = answers_raw.get(qid)
        if not isinstance(raw, dict):
            continue
        wire_type = raw.get("type", "")
        ir_type = SYSTEMONE_WIRE_TO_IR_TYPE.get(wire_type, wire_type)
        ans: dict[str, t.Any] = {"type": ir_type}
        if ir_type == "assertion":
            if "value" in raw:
                ans["value"] = bool(raw["value"])
            if "probability" in raw:
                try:
                    ans["probability"] = float(raw["probability"])
                except (TypeError, ValueError):
                    pass
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
            # legend handling for score-like assertion responses
            if "legend" in raw:
                ans["legend"] = raw["legend"]
        elif ir_type == "choice":
            if "choice" in raw:
                ans["choice"] = raw["choice"]
            if "confidence" in raw:
                try:
                    ans["confidence"] = float(raw["confidence"])
                except (TypeError, ValueError):
                    pass
            if "probabilities" in raw and isinstance(raw["probabilities"], dict):
                ans["probabilities"] = raw["probabilities"]
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
        elif ir_type == "score":
            if "score" in raw:
                try:
                    ans["score"] = float(raw["score"])
                except (TypeError, ValueError):
                    pass
            if "confidence" in raw:
                try:
                    ans["confidence"] = float(raw["confidence"])
                except (TypeError, ValueError):
                    pass
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
            # legend handling for systemone score answers
            if "legend" in raw:
                ans["legend"] = raw["legend"]
        elif ir_type == "refusal":
            if "reason" in raw:
                ans["reason"] = raw["reason"]
        else:
            ans.update({k: v for k, v in raw.items() if k != "type"})
        result[qid] = ans  # type: ignore[assignment]
    return result


def _parse_openai_decisions(
    payload: t.Mapping[str, t.Any], question_ids: list[str]
) -> dict[str, DecisionAnswer]:
    """Response shape {model, answers: [{name, type, ...}], usage}.

    Ported from llm_rosetta/converters/decisions/openai.py
    """
    answers_raw = payload.get("answers")
    if not isinstance(answers_raw, list):
        raise ProviderError("decision response has no answers list")
    # index by name
    by_name: dict[str, dict[str, t.Any]] = {}
    for item in answers_raw:
        if isinstance(item, dict) and "name" in item:
            by_name[str(item["name"])] = item

    result: dict[str, DecisionAnswer] = {}
    for qid in question_ids:
        raw = by_name.get(qid)
        if raw is None:
            continue
        wire_type = raw.get("type", "")
        # reverse map: predicate -> assertion
        if wire_type == "predicate":
            ir_type = "assertion"
        else:
            ir_type = wire_type
        ans: dict[str, t.Any] = {"type": ir_type}
        if ir_type == "assertion":
            if "value" in raw:
                ans["value"] = bool(raw["value"])
            if "probability" in raw:
                try:
                    ans["probability"] = float(raw["probability"])
                except (TypeError, ValueError):
                    pass
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
        elif ir_type == "choice":
            if "choice" in raw:
                ans["choice"] = raw["choice"]
            if "confidence" in raw:
                try:
                    ans["confidence"] = float(raw["confidence"])
                except (TypeError, ValueError):
                    pass
            if "probabilities" in raw and isinstance(raw["probabilities"], dict):
                ans["probabilities"] = raw["probabilities"]
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
        elif ir_type == "score":
            if "score" in raw:
                try:
                    ans["score"] = float(raw["score"])
                except (TypeError, ValueError):
                    pass
            if "confidence" in raw:
                try:
                    ans["confidence"] = float(raw["confidence"])
                except (TypeError, ValueError):
                    pass
            if "reasoning" in raw:
                ans["reasoning"] = raw["reasoning"]
        elif ir_type == "refusal":
            if "reason" in raw:
                ans["reason"] = raw["reason"]
        else:
            ans.update({k: v for k, v in raw.items() if k not in ("type", "name")})
        result[qid] = ans  # type: ignore[assignment]
    return result


# ---------------------------------------------------------------------------
# Provider-agnostic helper
# ---------------------------------------------------------------------------


def decisions_score(answer: DecisionAnswer) -> float | None:
    """Extract a scalar for reranking from any decision answer.

    assertion -> probability, choice -> confidence or max probability, score -> score value
    """
    atype = answer.get("type", "")
    if atype == "assertion":
        prob = answer.get("probability")  # type: ignore[attr-defined]
        if isinstance(prob, (int, float)):
            return float(prob)
        val = answer.get("value")  # type: ignore[attr-defined]
        if isinstance(val, bool):
            return 1.0 if val else 0.0
        return None
    if atype == "choice":
        conf = answer.get("confidence")  # type: ignore[attr-defined]
        if isinstance(conf, (int, float)):
            return float(conf)
        probs = answer.get("probabilities")  # type: ignore[attr-defined]
        if isinstance(probs, dict) and probs:
            try:
                return max(float(v) for v in probs.values())
            except (TypeError, ValueError):
                return None
        return None
    if atype == "score":
        score = answer.get("score")  # type: ignore[attr-defined]
        if isinstance(score, (int, float)):
            return float(score)
        return None
    return None
