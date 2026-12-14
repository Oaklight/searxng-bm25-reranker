"""Provider wire formats and transport for the semantic reranker.

Payload shapes are ported from ``Oaklight/llm-rosetta`` —
see ``searxng_sem_reranker._rosetta`` for per-format provenance.
HTTP, retry, and response parsing come from vendored zerodep modules.
"""

from __future__ import annotations

import typing as t

from ._rosetta.decisions import (
    DECISION_FORMATS,
    decision_body,
    decisions_score,
    parse_decision,
)
from ._rosetta.embeddings import ProviderError, embedding_body, parse_embeddings
from ._rosetta.rerank import parse_rerank, rerank_body
from ._vendor import httpclient, retry


_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def embed(stage: t.Any, texts: list[str], *, query: bool) -> list[list[float]]:
    """Embed a batch of texts with the stage\'s configured format."""
    url = _require_endpoint(stage)
    body = embedding_body(stage, texts, query=query)
    payload = post_json(url, body, stage.resolve_key(), _timeout(stage))
    return parse_embeddings(stage.format, payload, len(texts))


def rerank(stage: t.Any, query: str, documents: list[str]) -> list[float | None]:
    """Score documents against a query; missing indices stay ``None``."""
    url = _require_endpoint(stage)
    body = rerank_body(stage, query, documents)
    payload = post_json(url, body, stage.resolve_key(), _timeout(stage))
    return parse_rerank(payload, len(documents))


def decide(stage: t.Any, state: str, questions: dict) -> dict:
    """Run a decision stage and return IR answers keyed by question id."""
    url = _require_endpoint(stage)
    body = decision_body(stage, state, questions)
    payload = post_json(url, body, stage.resolve_key(), _timeout(stage))
    return parse_decision(stage.format, payload, list(questions.keys()))


def post_json(
    url: str,
    body: t.Mapping[str, t.Any],
    api_key: str,
    timeout_s: float,
) -> dict[str, t.Any]:
    """POST JSON with one bounded retry on 429, 5xx, and transport errors."""
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def _do() -> dict[str, t.Any]:
        response = httpclient.post(
            url,
            json=body,
            headers=headers,
            timeout=timeout_s,
            max_redirects=0,
            max_response_size=_MAX_RESPONSE_BYTES,
        )
        if not isinstance(response, httpclient.Response):
            raise ProviderError("provider returned a streaming response")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ProviderError("provider response is not a JSON object")
        return payload

    try:
        return retry.retry_call(
            _do,
            max_retries=1,
            base_delay=0.2,
            retry_on=_retryable,
        )
    except ProviderError:
        raise
    except httpclient.ResponseTooLargeError as exc:
        raise ProviderError(
            f"provider response from {url} exceeded {_MAX_RESPONSE_BYTES} bytes"
        ) from exc
    except httpclient.HTTPError as exc:
        raise ProviderError(
            f"HTTP {exc.status_code} from {url}: {_excerpt(exc.body)}",
            status_code=exc.status_code,
        ) from exc
    except (httpclient.HttpClientError, ValueError, OSError) as exc:
        raise ProviderError(f"request to {url} failed: {exc}", retryable=True) from exc


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpclient.HTTPError):
        return exc.status_code == 429 or 500 <= exc.status_code < 600
    return isinstance(
        exc, (httpclient.HttpConnectionError, httpclient.HttpTimeoutError)
    )


def _require_endpoint(stage: t.Any) -> str:
    url = stage.url
    if not url.startswith(("http://", "https://")):
        raise ProviderError("url is empty or not an HTTP URL")
    return url


def _timeout(stage: t.Any) -> float:
    return max(stage.timeout_ms / 1000.0, 0.001)


def _excerpt(body: t.Any) -> str:
    text = body if isinstance(body, str) else str(body)
    return text[:200].replace("\n", " ")


__all__ = [
    "DECISION_FORMATS",
    "ProviderError",
    "decide",
    "decision_body",
    "decisions_score",
    "embed",
    "embedding_body",
    "parse_decision",
    "parse_embeddings",
    "parse_rerank",
    "post_json",
    "rerank",
    "rerank_body",
]
