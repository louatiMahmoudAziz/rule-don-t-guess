"""The pilot's direct, native-tool CodeAct and two rule-based verification baselines."""

from dataclasses import asdict
import json

from baselines.chat import user
from baselines.labels import classify
from e1 import benchmark, inference
from e3.calls import Limit, emit
from e3.sandbox import Sandbox
from inference_cost import DEFAULT_COEFFICIENTS
from oolong_pairs import interpret, routes, scorer, systems
from oolong_pairs.records import FAIL

OURS = ("ours-10", "ours-full")


def schema(value):
    """Translate the frozen Gemini schema's uppercase types to JSON Schema."""
    if isinstance(value, dict):
        return {k: v.lower() if k == "type" else schema(v) for k, v in value.items()}
    if isinstance(value, list):
        return list(map(schema, value))
    return value


TOOLS = [
    dict(type="function", function=schema(item))
    for item in systems.CODEACT_TOOLS[0]["functionDeclarations"]
]


def codeact(chat, context, question):
    messages = [
        dict(role="system", content=systems.CODEACT_GEMINI_SYSTEM),
        *user(context + "\n" + question),
    ]
    # As in the native-tool pilot, records appear in the chat, not as a Python variable.
    with Sandbox(chat, "") as worker:
        for turn in range(1, chat.cfg.iterations + 1):
            msg = chat.turn_request("codeact", messages, tools=TOOLS)
            actions = msg.get("tool_calls")
            if not actions:
                return msg["content"], dict(ended_by="reply_without_tool_call", turns=turn)
            messages.append(dict(role="assistant", content=msg.get("content"), tool_calls=actions))
            seen = set()
            for action in actions:
                key = action["id"]
                if not isinstance(key, str) or not key or key in seen or action["type"] != "function":
                    raise ValueError("Invalid tool call identifier or type")
                seen.add(key)
                fn = action["function"]
                args = inference._json(fn["arguments"])
                name = fn["name"]
                if not isinstance(args, dict):
                    raise ValueError("Expected tool arguments object")
                emit(chat.trace, "tool", name=name, arguments=args, id=key)
                if name == "submit_answer":
                    answer = args["answer"]
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("Empty tool submission")
                    return answer, dict(ended_by=name, turns=turn)
                if name == "run_python":
                    if not isinstance(args["code"], str):
                        raise ValueError("Expected Python text")
                    result = worker.exchange(code=args["code"])
                    text = result["stdout"] + ("\n" + result["stderr"] if result["stderr"] else "")
                    clipped = text[:20000]
                    if len(text) > 20000:
                        clipped += f"... [{len(text) - 20000} chars truncated]"
                    reply = {"output": clipped}
                else:
                    reply = {"error": f"unknown tool {name!r}"}
                messages.append(dict(role="tool", tool_call_id=key, content=json.dumps(reply)))
    raise Limit("CodeAct iteration limit")


def interpret_question(chat, question):
    prompt = interpret.PROMPT.replace("{question}", question)
    fmt = dict(type="json_schema", json_schema=dict(name="predicate", schema=schema(interpret.SCHEMA)))
    for attempt in range(2):
        msg = chat.turn_request("interpret", user(prompt), response_format=fmt)
        try:
            parsed = interpret.spec_to_query(inference._json(msg["content"]))
            emit(chat.trace, "predicate", query=repr(parsed))
            return parsed
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
            emit(chat.trace, "invalid_predicate", attempt=attempt, error=str(exc))
    raise ValueError("InterpretQuery failed twice")


def ours(chat, records, question, cheap, variant):
    q = interpret_question(chat, question)
    n = len(records)
    # Original contract is cheap pass + f * n * strong per-record cost.
    # Positive scaling cancels. Integer planning credits avoid fractional drift.
    cap = n // 10 if variant == "ours-10" else n
    costs = routes.Costs(
        cheap=DEFAULT_COEFFICIENTS["Qwen3-4B"][0], strong=DEFAULT_COEFFICIENTS[chat.cfg.root][0]
    )
    contract = routes.Contract(n * costs.cheap + cap * costs.strong)
    ws = routes.Workspace(
        q,
        [r.user for r in records],
        [r.date for r in records],
        [r.text for r in records],
        benchmark.SEMANTICS,
    )
    strong = [FAIL] * n
    cache = {
        "cheap": ([x["label"] for x in cheap], [x["confidence"] for x in cheap]),
        "strong": (strong, [0.99] * n),
    }
    failures = 0
    while True:
        candidates, notes = routes.generate_routes(ws, contract, costs)
        chosen, why = routes.select(ws, candidates, contract, costs)
        emit(
            chat.trace,
            "route",
            step=ws.steps,
            candidates=[asdict(r) for r in candidates],
            chosen=asdict(chosen) if chosen else None,
            reason=why,
            notes=notes,
        )
        if chosen is None:
            break
        if chosen.g == "ClassifyBatch" and chosen.param("model") != "cheap":
            raise RuntimeError("Expected the frozen cheap-first policy")
        if chosen.g == "VerifyRecords":
            chunk = [records[i] for i in chosen.sigma]
            rows = classify(chat, chunk, ws.steps, "verify")
            for row in rows:
                strong[row["idx"]] = row["label"]
                failures += row["label"] == FAIL
        effect = routes.execute(ws, chosen, cache, costs)
        emit(chat.trace, "effect", step=ws.steps, effect=effect)
    if ws.pairs is None or len(ws.verified) > cap:
        raise RuntimeError(routes.status(ws))
    return "\n".join(scorer.format_pairs(ws.pairs)), dict(
        verified=len(ws.verified),
        max_verified=cap,
        failed_verifications=failures,
        steps=ws.steps,
        spec=repr(interpret.canonical(q)),
    )
