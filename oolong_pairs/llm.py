"""Minimal Gemini (Google AI Studio) client with full usage accounting.

Every call returns text plus a Usage record: input tokens, output tokens INCLUDING thinking
tokens (Google bills thinking as output), wall-clock seconds and the API-reported model version.
Transient errors are retried with backoff (oolong_pairs.retry).
"""
from __future__ import annotations
import json
import os
import sys
import time
from contextlib import contextmanager
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict

from .retry import with_retry

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"

# Standard paid-tier text prices, USD per 1M tokens, from https://ai.google.dev/gemini-api/docs/pricing
# (read 23 November 2026). "cached" is the price of input tokens served from Gemini's automatic
# (implicit) context cache, which the API reports as cachedContentTokenCount; those tokens are part of
# promptTokenCount and are billed at the cached rate instead of the input rate. gemini-4-argon's prices
# double on 1 December 2026; price_of applies the schedule by the date of pricing.
import datetime as _dt
PRICES = {
    "gemini-4-argon": {"in": 2.00, "out": 10.00, "cached": 0.10},
    "gemini-3.5-flash-lite": {"in": 0.30, "out": 2.50, "cached": 0.03},
}
PRICE_CHANGES = {"gemini-4-argon": (_dt.date(2026, 12, 1), {"in": 4.00, "out": 20.00, "cached": 0.20})}


def price_table(model: str, on: _dt.date | None = None) -> dict:
    on = on or _dt.date.today()
    for name, p in PRICES.items():
        if model == name or model.startswith(name):
            ch = PRICE_CHANGES.get(name)
            return ch[1] if ch and on >= ch[0] else p
    raise KeyError(f"no price for model {model!r}; add it to oolong_pairs/llm.py PRICES")


def price_of(model: str, tin: int, tout: int, cached: int = 0, on: _dt.date | None = None) -> float:
    p = price_table(model, on)
    cached = min(cached, tin)
    return (tin - cached) / 1e6 * p["in"] + cached / 1e6 * p["cached"] + tout / 1e6 * p["out"]


@dataclass
class Usage:
    calls: dict = field(default_factory=dict)     # model -> [calls, in_tok, out_tok, cached_in_tok]

    def add(self, model: str, tin: int, tout: int, n: int = 1, cached: int = 0):
        c = self.calls.setdefault(model, [0, 0, 0, 0])
        c[0] += n; c[1] += tin; c[2] += tout; c[3] += cached or 0

    def merge(self, other: "Usage"):
        for m, (n, a, b, k) in other.calls.items():
            self.add(m, a, b, n, k)

    @property
    def usd(self) -> float:
        return sum(price_of(m, a, b, k) for m, (n, a, b, k) in self.calls.items())

    def to_dict(self):
        return {"by_model": {m: {"calls": n, "in_tok": a, "out_tok": b, "cached_in_tok": k, "usd": round(price_of(m, a, b, k), 6)}
                             for m, (n, a, b, k) in self.calls.items()}, "usd": round(self.usd, 6), "cost_basis": "cache-aware"}


class ApiError(Exception):
    def __init__(self, status_code, body):
        super().__init__(f"HTTP {status_code}: {str(body)[:600]}")
        self.status_code = status_code


def api_key() -> str:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY in this terminal first.")
    return key.strip()


def _http(path: str, body: dict, timeout: float = 900):
    req = urllib.request.Request(f"{GEMINI_URL}/{path}", data=json.dumps(body).encode(),
                                 headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise ApiError(e.code, e.read().decode("utf-8", "replace")) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise ApiError(503, f"network error: {e!r}") from None


HTTP = _http          # replaced by a fake in tests

# ---- instrumentation: per-attempt call records (observation only; nothing here changes a request)
_RECORDERS: list = []


@contextmanager
def recording():
    """Collect one diagnostic record per API attempt made inside the block."""
    calls: list = []
    _RECORDERS.append(calls)
    try:
        yield calls
    finally:
        _RECORDERS.remove(calls)


def _record(rec: dict):
    for calls in _RECORDERS:
        calls.append(rec)


CONTENT_FILTER = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY", "LANGUAGE"}


def classify_empty(calls: list) -> str:
    """Name the most specific identifiable cause of an empty reply from its attempt records."""
    if not calls:
        return "unidentified: no call records"
    if any(c.get("error") for c in calls):
        return "api_failure: " + next(c["error"] for c in calls if c.get("error"))[:200]
    last = calls[-1]
    f = last.get("finish_reason") or ""
    if f == "MAX_TOKENS":
        return "output_token_limit (finish MAX_TOKENS)"
    if f in ("MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"):
        return f"tool_call_failure ({f}): the model attempted a tool call the API rejected; no text was returned"
    if f.startswith("BLOCKED:") or f in CONTENT_FILTER:
        return f"content_filter ({f})"
    if last.get("thought_parts", 0) and not last.get("text_chars"):
        return f"only_thinking_returned (finish {f or 'none'})"
    if f == "NO_CANDIDATE":
        return "no_candidate_returned"
    return f"unidentified (finish {f or 'none'}, {last.get('n_parts', 0)} parts, usage {last.get('usage')})"


def generate(model: str, messages, system: str | None = None, schema: dict | None = None,
             usage: Usage | None = None, api_retries: int = 6):
    """messages: a string, or a list of {"role": "user"|"assistant", "content": str}.
    Returns (text, finish_reason). Adds the call's tokens to `usage`."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                         for m in messages]}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if schema:
        body["generationConfig"] = {"responseMimeType": "application/json", "responseSchema": schema}
    finish = ""
    prompt_chars = sum(len(m["content"]) for m in messages) + len(system or "")
    for attempt in range(3):                       # an empty reply is retried, then reported as empty
        t_call = time.perf_counter()
        try:
            r, n_retries = with_retry(lambda: HTTP(f"models/{model}:generateContent", body), api_retries)
        except Exception as e:
            _record({"api": "rest", "model": model, "attempt": attempt, "prompt_chars": prompt_chars,
                     "n_messages": len(messages), "latency_s": round(time.perf_counter() - t_call, 2),
                     "error": f"{type(e).__name__}: {e}"})
            raise
        cands = r.get("candidates") or [{}]
        parts = cands[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = r.get("usageMetadata", {})
        if usage is not None:
            usage.add(model, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                      cached=u.get("cachedContentTokenCount", 0))
        finish = cands[0].get("finishReason", "") or ("BLOCKED:" + r.get("promptFeedback", {}).get("blockReason", "")
                                                       if r.get("promptFeedback", {}).get("blockReason") else "NO_CANDIDATE")
        _record({"api": "rest", "model": model, "attempt": attempt, "prompt_chars": prompt_chars,
                 "n_messages": len(messages), "latency_s": round(time.perf_counter() - t_call, 2),
                 "transient_retries": n_retries, "finish_reason": finish,
                 "block_reason": r.get("promptFeedback", {}).get("blockReason"),
                 "n_candidates": len(r.get("candidates") or []), "n_parts": len(parts),
                 "thought_parts": sum(1 for p in parts if p.get("thought")), "text_chars": len(text),
                 "usage": u, "safety": cands[0].get("safetyRatings"), "model_version": r.get("modelVersion")})
        if text.strip():
            break
    return text, finish


def generate_turn(model: str, contents: list, system: str | None = None, tools: list | None = None,
                  usage: Usage | None = None, api_retries: int = 6):
    """One turn of a native function-calling conversation. `contents` is in the API's own format and
    the returned `content` must be appended to it unchanged (it can carry thought signatures).
    Returns (content, finish_reason, text, function_calls). A reply with neither text nor a function
    call is retried twice, as in generate()."""
    body = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if tools:
        body["tools"] = tools
    prompt_chars = len(json.dumps(contents)) + len(system or "")
    content, finish, text, fcalls = {"role": "model", "parts": []}, "", "", []
    for attempt in range(3):
        t_call = time.perf_counter()
        try:
            r, n_retries = with_retry(lambda: HTTP(f"models/{model}:generateContent", body), api_retries)
        except Exception as e:
            _record({"api": "rest-tools", "model": model, "attempt": attempt, "prompt_chars": prompt_chars,
                     "latency_s": round(time.perf_counter() - t_call, 2), "error": f"{type(e).__name__}: {e}"})
            raise
        cands = r.get("candidates") or [{}]
        content = cands[0].get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        parts = content.get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
        u = r.get("usageMetadata", {})
        if usage is not None:
            usage.add(model, u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0),
                      cached=u.get("cachedContentTokenCount", 0))
        finish = cands[0].get("finishReason", "") or ("BLOCKED:" + r.get("promptFeedback", {}).get("blockReason", "")
                                                       if r.get("promptFeedback", {}).get("blockReason") else "NO_CANDIDATE")
        _record({"api": "rest-tools", "model": model, "attempt": attempt, "prompt_chars": prompt_chars,
                 "latency_s": round(time.perf_counter() - t_call, 2), "transient_retries": n_retries, "finish_reason": finish,
                 "block_reason": r.get("promptFeedback", {}).get("blockReason"), "n_candidates": len(r.get("candidates") or []),
                 "n_parts": len(parts), "thought_parts": sum(1 for p in parts if p.get("thought")), "text_chars": len(text),
                 "function_calls": [{"name": f.get("name"), "arg_chars": len(json.dumps(f.get("args", {})))} for f in fcalls],
                 "usage": u, "model_version": r.get("modelVersion")})
        if text.strip() or fcalls:
            break
    return content, finish, text, fcalls
