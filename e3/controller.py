"""Adapt rlms 0.1.3 at the environment and inference boundaries, preserving its turn loop."""

from __future__ import annotations

import re
import time
import traceback
from contextlib import contextmanager
from importlib.metadata import version

from rlm import RLM, TimeoutExceededError, TokenLimitExceededError
from rlm.core.types import CodeBlock, REPLResult

from .calls import Calls, Limit, accounting, emit
from .sandbox import Sandbox

if version("rlms") != "0.1.3":
    raise RuntimeError("E3 requires the pilot controller rlms==0.1.3")

PAPER_ADAPTED = """Solve the user's question over a potentially large string stored in a persistent Python
REPL variable named context. Inspect its structure before deciding how to split the work. Submit
Python using fenced ```repl blocks. Only printed output is visible in subsequent turns. Long feedback
is clipped, so keep intermediate results in variables and print small samples.
Delegate semantic work on suitable slices to llm_query(prompt) or llm_query_batched(list_of_prompts).
These calls return text or an ordered list of texts. Give each submodel its own instructions and the
relevant data. It has no access to your variables. Compare and aggregate the answers in Python.
Once you have checked your answer, send a separate response consisting entirely of FINAL(answer text)
or FINAL_VAR(variable_name) to return the contents of a REPL variable. Never place either submission
inside a code fence."""


class Controller(RLM):
    def __init__(self, calls, environment):
        cfg = calls.cfg
        self.calls = calls
        self.repl = environment
        self.submission = "answer"
        super().__init__(
            backend="openai",
            backend_kwargs={"model_name": cfg.root},
            max_depth=1,
            max_iterations=cfg.iterations,
            max_timeout=cfg.wall_seconds or None,
            max_tokens=cfg.max_tokens,
            compaction=False,
        )

    @contextmanager
    def _spawn_completion_context(self, prompt):
        # Never construct rlms' local environment or its network-facing LM handler.
        yield self.calls, self.repl

    def _setup_prompt(self, prompt, root_prompt=None):
        if self.calls.cfg.variant != "paper-adapted":
            return super()._setup_prompt(prompt, root_prompt)
        return [
            dict(role="system", content=PAPER_ADAPTED),
            dict(
                role="user",
                content=f"{root_prompt}\nThe context is a string of {len(prompt)} characters.",
            ),
        ]

    def _completion_turn(self, prompt, lm_handler, environment):
        iteration = super()._completion_turn(prompt, lm_handler, environment)
        if self.calls.cfg.variant == "paper-adapted":
            for block in iteration.code_blocks:
                block.result.final_answer = None
            text = iteration.response.strip()
            if not iteration.code_blocks:
                variable = re.fullmatch(r"FINAL_VAR\(([a-zA-Z_]\w*)\)", text)
                literal = re.fullmatch(r"FINAL\((.*)\)", text, re.S)
                if variable or literal:
                    if variable:
                        result = environment.exchange(variable=variable[1])
                        value, err = result["final"], result["stderr"]
                        self.submission = "FINAL_VAR"
                    else:
                        value, err = literal[1], ""
                        self.submission = "FINAL"
                    iteration.code_blocks.append(
                        CodeBlock(
                            code="",
                            result=REPLResult(stdout="", stderr=err, locals={}, final_answer=value),
                        )
                    )
        emit(
            self.calls.trace,
            "turn_end",
            turn=self.calls.turn,
            blocks=len(iteration.code_blocks),
            seconds=iteration.iteration_time,
        )
        return iteration

    def _default_answer(self, message_history, lm_handler):
        self.submission = "iteration_fallback"
        emit(self.calls.trace, "fallback_requested")
        return super()._default_answer(message_history, lm_handler)


def run_query(cfg, context, question, trace, *, environment=Sandbox):
    calls = Calls(cfg, trace)
    emit(trace, "task", context=context, question=question)
    repl = None
    response = ""
    method = None
    error = None
    status = "failed"
    try:
        with environment(calls, context) as repl:
            controller = Controller(calls, repl)
            result = controller.completion(context, root_prompt=question)
            calls.remaining()
            response = str(result.response)
            method = controller.submission
            status = "fallback" if method == "iteration_fallback" else "submitted"
    except Exception as exc:
        if isinstance(exc, (Limit, TimeoutExceededError, TokenLimitExceededError)):
            status = "limit"
        error = f"{type(exc).__name__}: {exc}"
        emit(
            trace,
            "exception",
            error=error,
            traceback=traceback.format_exc(),
            partial_model=getattr(exc, "partial_answer", None),
        )
    record = dict(
        status=status,
        answer=response,
        method=method,
        error=error,
        unsubmitted_content=repl.partial if repl is not None and status in ("limit", "failed") else None,
        latency_seconds=time.monotonic() - calls.start,
        usage=accounting(calls.records),
    )
    emit(trace, "query_end", **record)
    return record, calls.records
