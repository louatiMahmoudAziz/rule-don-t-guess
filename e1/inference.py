"""Strong-only inference on (index, text). No dataset, query answers or scoring access."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from oolong_pairs import records, retry
from scripts import classify

BATCH = 25
TOKENS_PER_RECORD = 60


@dataclass(frozen=True)
class Settings:
    model: str
    seeds: tuple[int, int, int] = (101, 202, 303)
    temperature: float = 0.7
    top_p: float = 1.0
    disable_thinking: bool = False
    timeout: float = 600
    retries: int = 2
    api_retries: int = 6

    def __post_init__(self):
        if not self.model.strip():
            raise ValueError("Supply a served model id")
        if (
            len(self.seeds) != 3
            or len(set(self.seeds)) != 3
            or any(type(s) is not int or not 0 <= s < 2**31 for s in self.seeds)
        ):
            raise ValueError("Pass three distinct nonnegative 31-bit seeds")
        if not 0 < self.temperature <= 2 or not 0 < self.top_p <= 1:
            raise ValueError("Use nonzero sampling for independent passes")
        if (
            not math.isfinite(self.timeout)
            or self.timeout <= 0
            or min(self.retries, self.api_retries) < 0
        ):
            raise ValueError("Invalid timeout or retry limit")


def request_body(settings, chunk, seed, batch, validation_try):
    items = "\n".join(f"{r.idx}: {r.text}" for r in chunk)
    # Stable streams for independent batches and validation retries, even after a restart.
    key = f"e1:{seed}:{batch}:{validation_try}"
    request_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big") & 0x7FFFFFFF
    body = dict(
        model=settings.model,
        messages=[{"role": "user", "content": classify.PROMPT.format(items=items)}],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "labels", "strict": True, "schema": classify.SCHEMA},
        },
        max_tokens=TOKENS_PER_RECORD * len(chunk) + 200,
        seed=request_seed,
        temperature=settings.temperature,
        top_p=settings.top_p,
    )
    if settings.disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def endpoint_url(url):
    u = urlsplit(url)
    if (
        u.scheme not in ("http", "https")
        or not u.hostname
        or u.username is not None
        or u.query
        or u.fragment
    ):
        raise ValueError("Use a chat completions URL without credentials, query or fragment")
    if not u.path.endswith("/chat/completions"):
        raise ValueError("Supply the full chat completions URL")
    return u


def post(endpoint, body, timeout):
    """Exactly one POST. No redirect handling, SDK retries or environment proxies."""
    url = endpoint_url(endpoint)
    connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("E1_API_KEY"):
        headers["Authorization"] = f"Bearer {token}"
    client = connection(url.hostname, url.port, timeout=timeout)
    try:
        client.request(
            "POST", url.path, body=json.dumps(body, allow_nan=False).encode(), headers=headers
        )
        response = client.getresponse()
        return response.status, response.read()
    finally:
        client.close()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid(value):
    raise ValueError(f"Non-finite JSON constant {value}")


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        _invalid(value)
    return number


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid, parse_float=_finite)


def parse_reply(text, chunk):
    """Enforce the original schema and id order before invoking its permissive parser."""
    obj = _json(text)
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], list):
        raise ValueError("Expected a single items array")
    for row, rec in zip(obj["items"], chunk, strict=True):
        if not isinstance(row, dict) or set(row) != {"id", "label", "confidence"}:
            raise ValueError("Invalid classification fields")
        if type(row["id"]) is not int or row["id"] != rec.idx:
            raise ValueError(f"Expected id {rec.idx}")
        if row["label"] not in records.LABELS or type(row["confidence"]) not in (int, float):
            raise ValueError("Invalid label or confidence type")
    return classify.parse(text, chunk)


def _response(attempt, raw):
    try:
        attempt["response_body"] = raw.decode("utf-8")
    except UnicodeDecodeError:
        attempt["response_base64"] = base64.b64encode(raw).decode("ascii")
        raise
    obj = _json(attempt["response_body"])
    if not isinstance(obj, dict):
        raise ValueError("Expected a response object")
    attempt["reported_model"] = obj.get("model")
    # Preserve all provider usage fields, even for invalid or incomplete generations.
    attempt["usage"] = obj.get("usage")
    return obj


def perform(attempt, chunk, timeout):
    """Update the trace in place. A rejected reply still carries its measured time and usage."""
    start = time.perf_counter()
    try:
        status, raw = post(attempt["endpoint"], attempt["request"], timeout)
    except (OSError, http.client.HTTPException) as exc:
        if isinstance(exc, http.client.IncompleteRead):
            attempt["partial_response_base64"] = base64.b64encode(exc.partial).decode("ascii")
        attempt.update(outcome="transient", error=f"{type(exc).__name__}: {exc}")
        return None
    finally:
        attempt["latency_seconds"] = time.perf_counter() - start
    attempt["http_status"] = status
    try:
        result = _response(attempt, raw)
    except (ValueError, RecursionError) as exc:
        if 200 <= status < 300:
            attempt.update(outcome="invalid", error=f"response_json: {exc}")
            return None
    if not 200 <= status < 300:
        transient = retry.is_transient(classify.ApiError(status, ""))
        attempt.update(outcome="transient" if transient else "fatal", error=f"HTTP {status}")
        return None
    try:
        choice = result["choices"][0]
        finish = attempt["finish_reason"] = choice.get("finish_reason")
        if finish in ("length", "max_tokens", "max_output_tokens"):
            raise ValueError(f"Truncated reply ({finish})")
        if finish not in ("stop", None):
            raise ValueError(f"Unexpected finish_reason {finish!r}")
        rows = parse_reply(choice["message"]["content"], chunk)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as exc:
        attempt.update(outcome="invalid", error=f"{type(exc).__name__}: {exc}")
        return None
    attempt["outcome"] = "ok"
    return rows
