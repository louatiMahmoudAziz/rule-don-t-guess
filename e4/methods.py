"""Frozen public implementation and a separate, predicate-supplied Algorithm 5."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import sys
from types import SimpleNamespace

from baselines.labels import map_labels
from e1.benchmark import SEMANTICS
from e3.calls import emit
from oolong_pairs import queries, scorer, systems
from oolong_pairs.records import FAIL

VARIANTS = ("public", "forced-qa", "pairwise")


def public(chat, context, question, force_qa):
    if hashlib.sha256(systems.LAMBDA_FILE.read_bytes()).hexdigest() != systems.LAMBDA_SHA:
        raise ValueError("λ-RLM source changed")
    # Own the imported namespace for just this query. Keep the detector, planning,
    # code generation, combinators and LocalREPL. Bypass the socket and SDK transport.
    name = "_e4_private_lambda"
    try:
        module = systems._load(name, systems.LAMBDA_FILE)
    finally:
        sys.modules.pop(name, None)
    diagnosis = dict(question_in_prompts=[])
    errors = []

    class Local(module.LocalREPL):
        def _llm_query(self, prompt, model=None):
            diagnosis["question_in_prompts"].append(question.strip() in prompt)
            try:
                return chat.ask("executor", prompt)
            except Exception as exc:
                errors.append(exc)
                raise

        def execute_code(self, code):
            emit(chat.trace, "public_executor", code=code)
            result = super().execute_code(code)
            emit(chat.trace, "public_result", stdout=result.stdout, stderr=result.stderr)
            if errors:
                raise errors[0]
            return result

    class Observed(module.LambdaRLM):
        def _parse_task_type(self, response):
            detected = super()._parse_task_type(response)
            chosen = module.TaskType.QA if force_qa else detected
            diagnosis.update(detected=detected.value, selected=chosen.value)
            emit(chat.trace, "detector", raw=response, **diagnosis)
            return chosen

        def _build_phi_code(self, plan, query=""):
            diagnosis["question_extracted"] = query.strip() == question.strip()
            emit(chat.trace, "plan", plan=asdict(plan), query=query)
            return super()._build_phi_code(plan, query)

    client = SimpleNamespace(
        completion=lambda prompt: chat.ask("detect", prompt), get_usage_summary=chat.get_usage_summary
    )
    module.get_client = lambda *_: client
    module.LMHandler = lambda _: nullcontext(SimpleNamespace(address=None))
    module.LocalREPL = Local
    runner = Observed(
        backend="openai",
        backend_kwargs={"model_name": chat.cfg.root},
        context_window_chars=systems.LAMBDA_CONTEXT_WINDOW,
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    result = runner.completion(prompt)
    emit(chat.trace, "diagnosis", **diagnosis)
    return result.response, diagnosis


def pairwise(chat, records, qid):
    # Algorithm 5 takes the predicate as an input. Only record IDs and texts reach M.
    rows = map_labels(chat, records)
    groups = defaultdict(list)
    for rec, row in zip(records, rows, strict=True):
        groups[rec.user].append((row["label"], rec.date))
    predicate = queries.QUERIES[qid]
    eligible = {
        uid: queries.eligibility(predicate, *queries.summarize(items), SEMANTICS)
        for uid, items in groups.items()
    }
    emit(chat.trace, "filter", predicate=repr(predicate), eligibility=eligible)
    pairs = queries.construct_pairs(eligible)
    answer = "\n".join(scorer.format_pairs(pairs))
    emit(chat.trace, "cross", pairs=sorted(pairs))
    return answer, dict(
        predicate_supplied=True, failed_records=sum(row["label"] == FAIL for row in rows)
    )
