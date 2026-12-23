"""Only the proposal function differs between E2 arms. No model-generated code."""

from __future__ import annotations

from dataclasses import asdict
import json
import math

from baselines.chat import user
from baselines.labels import classify
from e1 import benchmark, inference
from e3.calls import Limit, emit
from inference_cost import DEFAULT_COEFFICIENTS
from oolong_pairs import routes, scorer
from oolong_pairs.records import FAIL

VERIFY_BATCH = 5
PLAN_TOKENS = 128
PROMPT = """Choose exactly one next operation for an unordered user-pair query. Maximize final pair
F1 subject to the remaining resources. You cannot answer directly. The executor alone sets costs,
models and effects. Choose only from legal_operations. Use an empty ids array except for VerifyRecords.
ClassifyBatch reads the next fixed batch from the shared classification cache.
AggregateUsers builds user summaries or refreshes all stale summaries.
VerifyRecords rechecks one to max_batch distinct eligible record IDs with the strong model.
Each eligible row gives [id, confidence in current label, maximum number of pairs changed by a
single alternative label]. Rows are in ID order. You may finish with verification budget left.
ConstructPairs submits the current deterministic answer and ends the run.
Return a JSON object containing only operation and ids.
State:
"""
SCHEMA = dict(
    type="object",
    additionalProperties=False,
    required=["operation", "ids"],
    properties=dict(
        operation=dict(type="string", enum=list(routes.OPS)),
        ids=dict(type="array", items=dict(type="integer"), maxItems=VERIFY_BATCH),
    ),
)
FORMAT = dict(type="json_schema", json_schema=dict(name="route", strict=True, schema=SCHEMA))


def observation(ws, contract, cap, chat):
    """A neutral action space. No gold, record texts, rule ranking or verifier outputs."""
    pending = ws.pending
    eligible = []
    remaining = cap - len(ws.verified)
    if pending:
        legal = ["ClassifyBatch"]
    elif not ws.summaries_current:
        legal = ["AggregateUsers"]
    else:
        legal = ["ConstructPairs"]
        if remaining:
            eligible = [
                [i, ws.conf[i], ws.summaries.impact(i)]
                for i, source in enumerate(ws.source)
                if source == "cheap" and i not in ws.verified
            ]
            if eligible:
                legal.insert(0, "VerifyRecords")
    return dict(
        state=ws.view(contract),
        predicate=repr(ws.q),
        legal_operations=legal,
        next_batch=pending[: inference.BATCH],
        stale_users=ws.stale_users,
        eligible=eligible,
        max_batch=min(VERIFY_BATCH, remaining, len(eligible)),
        verification_left=remaining,
        units_headroom=chat.cfg.max_cost - chat.units,
        tokens_headroom=chat.cfg.max_tokens - chat.tokens,
        calls_left=chat.cfg.max_calls - len(chat.records),
    )


def rule(ws, contract, costs):
    ranked, _ = routes.generate_routes(
        ws, contract, costs, classify_batch=inference.BATCH, verify_batch=VERIFY_BATCH
    )
    # The first ranked R1 is always the cached cheap pass. No fresh strong classification in E2.
    first = ranked[0]
    if first.g == "ClassifyBatch" and first.param("model") != "cheap":
        raise ValueError("Expected cheap-first R1")
    return dict(operation=first.g, ids=list(first.sigma) if first.g == "VerifyRecords" else [])


def llm(chat, view):
    prompt = PROMPT + json.dumps(view, separators=(",", ":"), allow_nan=False)
    # Planning gets its own seed stream. The shared interpreter uses the pair seed directly.
    seed = (1 << 30) + (chat.cfg.seed + chat.turn) % (1 << 30)
    msg = chat.turn_request(
        "plan", user(prompt), response_format=FORMAT, max_tokens=PLAN_TOKENS, seed=seed
    )
    return inference._json(msg["content"])


def materialize(proposal, view, costs):
    """Bind only legal operations. The planner cannot assign cost, model, limits or results."""
    if not isinstance(proposal, dict) or set(proposal) != {"operation", "ids"}:
        raise ValueError("Expected operation and ids")
    op, ids = proposal["operation"], proposal["ids"]
    if op not in view["legal_operations"] or not isinstance(ids, list):
        raise ValueError("Illegal operation or scope")
    if op != "VerifyRecords" and ids:
        raise ValueError("Only verification takes an explicit scope")
    if op in ("ClassifyBatch", "VerifyRecords"):
        cached = op == "ClassifyBatch"
        if not cached:
            pool = {row[0] for row in view["eligible"]}
            if (
                not 1 <= len(ids) <= view["max_batch"]
                or any(type(i) is not int or i not in pool for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("Invalid verification scope")
        scope = tuple(view["next_batch"] if cached else ids)
        model = "cheap" if cached else "strong"
        cost = len(scope) * costs.of(model)
        return routes.Route(
            op,
            scope,
            (("model", model),),
            (("max_cost", cost), ("max_records", len(scope))),
            cost,
            "R1" if cached else "R2",
            op,
            labels_new=len(scope) if cached else 0,
        )
    aggregate = op == "AggregateUsers"
    stale = tuple(view["stale_users"]) if aggregate else ()
    mode = ("incremental" if stale else "full") if aggregate else "final"
    return routes.Route(
        op, stale, (("mode", mode),), (("max_cost", 0),), 0, "R3" if aggregate else "R4", op
    )


def run(chat, arm, records, cheap, predicate, cap, stats):
    if arm not in ("rule", "llm"):
        raise ValueError("Unknown E2 arm")
    n = len(records)
    ws = routes.Workspace(
        predicate,
        [r.user for r in records],
        [r.date for r in records],
        [r.text for r in records],
        benchmark.SEMANTICS,
    )
    labels = [FAIL] * n
    cache = {
        "cheap": ([r["label"] for r in cheap], [r["confidence"] for r in cheap]),
        "strong": (labels, [0.99] * n),
    }
    # E5's integer planning weights implement an exact record cap. Raw HTTP costs are separate.
    costs = routes.Costs(DEFAULT_COEFFICIENTS["Qwen3-4B"][0], DEFAULT_COEFFICIENTS[chat.cfg.root][0])
    contract = routes.Contract(
        n * costs.cheap + cap * costs.strong, max_steps=math.ceil(n / inference.BATCH) + 2 * cap + 2
    )
    stats.update(steps=0, verified=0, verification_batches=0, failed_verifications=0)
    emit(
        chat.trace,
        "initial_state",
        predicate=repr(predicate),
        contract=asdict(contract),
        weights=asdict(costs),
    )
    while ws.pairs is None:
        if ws.steps >= contract.max_steps:
            raise Limit("Route step limit")
        view = observation(ws, contract, cap, chat)
        emit(chat.trace, "decision", step=ws.steps, view=view)
        proposal = rule(ws, contract, costs) if arm == "rule" else llm(chat, view)
        emit(chat.trace, "proposal", step=ws.steps, proposal=proposal)
        candidate = materialize(proposal, view, costs)
        chosen, why = routes.select(ws, [candidate], contract, costs)
        emit(
            chat.trace,
            "admission",
            step=ws.steps,
            candidate=asdict(candidate),
            accepted=chosen is not None,
            reason=why,
        )
        if chosen is None:
            raise Limit(why)
        if chosen.g == "VerifyRecords":
            # Pair the seed by verification round, independent of intervening planning calls.
            chunk = [records[i] for i in chosen.sigma]
            batch = stats["verification_batches"]
            stats["verification_batches"] += 1
            for row in classify(chat, chunk, batch, "verify"):
                labels[row["idx"]] = row["label"]
                stats["failed_verifications"] += row["label"] == FAIL
        effect = routes.execute(ws, chosen, cache, costs)
        stats.update(steps=ws.steps, verified=len(ws.verified))
        emit(
            chat.trace,
            "effect",
            step=ws.steps,
            effect=effect,
            view=ws.view(contract),
            verified=sorted(ws.verified),
        )
    if ws.pending or not ws.summaries_current or len(ws.verified) > cap or ws.spent > contract.budget:
        raise RuntimeError("Invalid terminal state")
    return "\n".join(scorer.format_pairs(ws.pairs))
