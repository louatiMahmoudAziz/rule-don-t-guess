"""Structured and tool-capable turns with E3's reservation policy and journal format."""

from __future__ import annotations

import base64
import http.client
import json
import time

from e3 import calls
from e3.calls import Limit, deadline, emit
from inference_cost import CostModel


class InferenceError(RuntimeError):
    """A failed HTTP or model-response attempt."""


class InferenceTimeout(InferenceError):
    """The request deadline expired or the server returned a timeout."""


def user(text):
    return [{"role": "user", "content": text}]


def _message(obj, model, tools):
    if obj.get("model") not in (None, model):
        raise ValueError("Unexpected served model")
    choice = obj["choices"][0]
    finish, msg = choice["finish_reason"], choice["message"]
    if finish == "length":
        raise ValueError("Truncated completion")
    if msg.get("tool_calls"):
        if not tools or finish not in ("tool_calls", "stop") or not isinstance(msg["tool_calls"], list):
            raise ValueError("Unexpected tool reply")
    elif finish != "stop" or not isinstance(msg.get("content"), str) or not msg["content"].strip():
        raise ValueError("Incomplete or empty reply")
    return msg


class Chat(calls.Calls):
    """All non-RLM conditions have one model. There is no inference channel from the worker."""

    def recursive(self, prompt):
        raise RuntimeError("CodeAct has no model tool")

    def ask(self, stage, prompt):
        return self.turn_request(stage, user(prompt))["content"]

    def turn_request(
        self, stage, messages, *, tools=None, response_format=None, seed=None, max_tokens=None
    ):
        self.turn += 1
        c = self.cfg
        rates = CostModel.resolve(c.root)
        cap = min(c.root_output, max_tokens or c.root_output)
        body = dict(
            model=c.root,
            messages=messages,
            max_tokens=cap,
            temperature=0.7,
            top_p=1.0,
            seed=c.seed + len(self.records) if seed is None else seed,
            chat_template_kwargs={"enable_thinking": False},
        )
        if tools:
            body.update(tools=tools, tool_choice="auto")
        if response_format:
            body.update(response_format=response_format)
        worst = c.context_limit * rates.input_coefficient + cap * max(
            0, rates.output_coefficient - rates.input_coefficient
        )
        for retry in range(c.retries + 1):
            timeout = min(self.remaining(), c.request_seconds)
            if (
                len(self.records) >= c.max_calls
                or self.tokens + c.context_limit > c.max_tokens
                or self.units + worst > c.max_cost
            ):
                raise Limit("call, token or normalized cost headroom exhausted")
            tag = dict(
                stage=stage,
                call_id=len(self.records) + 1,
                turn=self.turn,
                role="root",
                depth=0,
                parent=None,
                retry=retry,
            )
            emit(self.trace, "request", **tag, body=body, port=c.root_port, timeout=timeout)
            raw, usage, error, transient = None, {}, None, False
            timed_out = False
            response = dict(status=None)
            tic = time.monotonic()
            try:
                with deadline(timeout):
                    status, raw = calls.post(c.root_port, body, timeout)
                response["status"] = status
                timed_out = status in (408, 504)
                transient = status in (408, 409, 429) or status >= 500
                obj = json.loads(raw)
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                if status != 200:
                    raise ValueError(f"HTTP {status}")
                response["finish_reason"] = obj["choices"][0].get("finish_reason")
                msg = _message(obj, c.root, tools)
            except (OSError, http.client.HTTPException) as exc:
                transient = True
                timed_out = isinstance(exc, TimeoutError)
                if isinstance(exc, http.client.IncompleteRead):
                    raw = exc.partial
                    # A body may be complete JSON despite an incorrect HTTP length.
                    # Use only a successfully decoded usage object, never guess counts.
                    if stage in ("direct", "codeact"):
                        try:
                            obj = json.loads(raw)
                            if isinstance(obj, dict) and isinstance(obj.get("usage"), dict):
                                usage = obj["usage"]
                        except (ValueError, RecursionError):
                            pass
                error = f"{type(exc).__name__}: {exc}"
            except (KeyError, IndexError, ValueError, TypeError, AttributeError, RecursionError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            finally:
                charge = rates.account(
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                    latency_seconds=time.monotonic() - tic,
                )
                self.records.append(dict(**tag, **charge))
                if charge["missing_usage"]:
                    self.tokens += c.context_limit
                    self.units += max(worst, charge["known_cost"])
                else:
                    self.tokens += charge["input_tokens"] + charge["output_tokens"]
                    self.units += charge["normalized_cost"]
                if raw is not None:
                    try:
                        response["body"] = raw.decode("utf8")
                    except UnicodeDecodeError:
                        response["base64"] = base64.b64encode(raw).decode("ascii")
                if stage in ("direct", "codeact"):
                    response["failure_kind"] = (
                        "inference_timeout" if timed_out else "inference_error" if error else None
                    )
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
                return msg
            if not transient or retry == c.retries:
                if stage in ("direct", "codeact"):
                    failure = InferenceTimeout if timed_out else InferenceError
                    raise failure(error)
                raise RuntimeError(error)
            time.sleep(min(2 ** min(retry, 5), self.remaining()))
