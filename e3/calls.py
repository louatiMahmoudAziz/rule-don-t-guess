"""The only path from E3 to the two loopback completion servers."""

from __future__ import annotations

import base64
import http.client
import json
import os
import signal
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

from inference_cost import DEFAULT_COEFFICIENTS, CostModel, summarize


class Limit(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    variant: str = "relaxed"
    root: str = "Qwen3-32B"
    recursive: str = "Qwen3-4B"
    root_port: int = 8100
    recursive_port: int = 8101
    context_limit: int = 32768
    root_output: int = 8192
    recursive_output: int = 4096
    iterations: int = 30
    max_tokens: int = 2_000_000
    max_cost: int = 280_000_000
    max_calls: int = 512
    request_seconds: int = 900
    wall_seconds: int = 0
    retries: int = 0
    repl_seconds: int = 60
    memory_mb: int = 512
    frame_bytes: int = 4_194_304
    seed: int = 101

    def __post_init__(self):
        if self.variant not in ("pilot", "relaxed", "paper-adapted"):
            raise ValueError("Unknown E3 condition")
        if self.root not in DEFAULT_COEFFICIENTS or self.recursive not in DEFAULT_COEFFICIENTS:
            raise ValueError("Use a frozen Qwen3 model id")
        for key, value in asdict(self).items():
            if isinstance(value, int) and value < (
                0 if key in ("retries", "wall_seconds", "seed") else 1
            ):
                raise ValueError(f"Invalid {key}")
        if max(self.root_output, self.recursive_output) >= self.context_limit:
            raise ValueError("Output must leave room for a prompt")
        if max(self.root_port, self.recursive_port) > 65535 or self.root_port == self.recursive_port:
            raise ValueError("Use two distinct loopback ports")


def preset(variant):
    base = Config(variant=variant)
    return replace(base, request_seconds=300, wall_seconds=1200) if variant == "pilot" else base


def emit(file, event, **fields):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
    file.write(json.dumps(row, allow_nan=False) + "\n")
    file.flush()


def post(port, body, timeout):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {"Content-Type": "application/json"}
    if os.getenv("E3_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["E3_API_KEY"]
    try:
        client.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers=headers)
        r = client.getresponse()
        return r.status, r.read()
    finally:
        client.close()


@contextmanager
def deadline(seconds):
    # The Linux runner uses one main thread, including ordered batched calls.
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expire(*_):
        raise TimeoutError("E3 inference deadline")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def accounting(calls):
    def sensitivity(rate):
        model = CostModel("Qwen3-4B", 36, rate)
        return summarize(
            model.account(
                input_tokens=c["input_tokens"],
                output_tokens=c["output_tokens"],
                latency_seconds=c["latency_seconds"],
            )
            if c["model"] == model.model
            else c
            for c in calls
        )["normalized_cost"]

    return dict(
        total=summarize(calls),
        by_role={
            role: summarize(c for c in calls if c["role"] == role) for role in ("root", "recursive")
        },
        sensitivity_4b_output={str(rate): sensitivity(rate) for rate in (36, 60)},
    )


class Calls:
    """Single-threaded admission and accounting, including interrupted and rejected generations."""

    def __init__(self, cfg, trace):
        self.cfg, self.trace = cfg, trace
        self.start = time.monotonic()
        self.records = []
        self.tokens = self.units = self.turn = 0
        self.root_id = None

    def remaining(self):
        if not self.cfg.wall_seconds:
            return float("inf")
        left = self.start + self.cfg.wall_seconds - time.monotonic()
        if left <= 0:
            raise Limit("query wall time")
        return left

    def completion(self, messages):
        self.turn += 1
        return self.invoke("root", messages)

    def recursive(self, prompt):
        return self.invoke("recursive", [dict(role="user", content=prompt)])

    def get_usage_summary(self):
        # rlms' internal token counter. The authoritative record retains all unknowns.
        from rlm.core.types import ModelUsageSummary, UsageSummary

        return UsageSummary(
            model_usage_summaries={
                m: ModelUsageSummary(
                    row["call_count"],
                    row["input_tokens"]["known_sum"],
                    row["output_tokens"]["known_sum"],
                )
                for m, row in summarize(self.records)["by_model"].items()
            }
        )

    def invoke(self, role, messages):
        c = self.cfg
        rates = CostModel.resolve(getattr(c, role))
        port = getattr(c, role + "_port")
        output = getattr(c, role + "_output")
        # The paired servers enforce the same total context cap. Reserve the most costly split.
        worst = c.context_limit * rates.input_coefficient + output * max(
            0, rates.output_coefficient - rates.input_coefficient
        )
        body = dict(
            model=rates.model,
            messages=messages,
            max_tokens=output,
            temperature=0.7,
            top_p=1.0,
            seed=c.seed + len(self.records),
            chat_template_kwargs={"enable_thinking": False},
        )
        for retry in range(c.retries + 1):
            timeout = min(self.remaining(), c.request_seconds)
            if (
                len(self.records) >= c.max_calls
                or self.tokens + c.context_limit > c.max_tokens
                or self.units + worst > c.max_cost
            ):
                raise Limit("call, token or normalized cost headroom exhausted")
            call_id = len(self.records) + 1
            if role == "root":
                self.root_id = call_id
            tag = dict(
                call_id=call_id,
                turn=self.turn,
                role=role,
                depth=int(role == "recursive"),
                parent=None if role == "root" else self.root_id,
                retry=retry,
            )
            emit(self.trace, "request", **tag, body=body, port=port, timeout=timeout)
            start = time.monotonic()
            raw = None
            usage = {}
            response = dict(status=None)
            error = None
            transient = False
            try:
                with deadline(timeout):
                    status, raw = post(port, body, timeout)
                response["status"] = status
                transient = status in (408, 409, 429) or status >= 500
                obj = json.loads(raw)
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if status != 200:
                    raise ValueError(f"HTTP {status}")
                if obj.get("model") not in (None, rates.model):
                    raise ValueError("Unexpected served model")
                choice = obj["choices"][0]
                response["finish_reason"] = choice.get("finish_reason")
                content = choice["message"]["content"]
                if (
                    choice.get("finish_reason") != "stop"
                    or not isinstance(content, str)
                    or not content.strip()
                ):
                    raise ValueError("Unfinished or empty completion")
            except (OSError, http.client.HTTPException) as exc:
                transient = True
                error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, http.client.IncompleteRead):
                    raw = exc.partial
            except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                charge = rates.account(
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_seconds=time.monotonic() - start,
                )
                if raw is not None:
                    try:
                        response["body"] = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        response["base64"] = base64.b64encode(raw).decode("ascii")
                self.records.append(dict(**tag, **charge))
                if charge["missing_usage"]:
                    self.tokens += c.context_limit
                    self.units += max(worst, charge["known_cost"])
                else:
                    self.tokens += charge["input_tokens"] + charge["output_tokens"]
                    self.units += charge["normalized_cost"]
                emit(
                    self.trace,
                    "response",
                    **tag,
                    **response,
                    error=error,
                    charge=charge,
                    reserved_tokens=self.tokens,
                    reserved_units=self.units,
                )
            self.remaining()
            if self.tokens > c.max_tokens or self.units > c.max_cost:
                raise Limit("reported usage exceeded limit")
            if error is None:
                return content
            if not transient or retry == c.retries:
                raise RuntimeError(error)
            time.sleep(min(2 ** min(retry, 5), self.remaining()))
