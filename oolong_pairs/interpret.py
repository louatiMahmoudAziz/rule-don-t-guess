"""InterpretQuery: a model turns the natural-language question into the declarative query spec.

This replaces the hand transcription in queries.py at run time, so the end-to-end system reads
the same question text the other systems read. Its tokens are charged to the run.
"""
from __future__ import annotations
import json
from datetime import date
from .queries import Query, Role, Atom, DateRule
from .records import LABELS, LABEL_NAMES
from . import llm

LABEL_LIST = "\n".join(f"  {k} = {v}" for k, v in LABEL_NAMES.items())

PROMPT = f"""You translate a question about user-ID pairs into a JSON specification. Do not answer the question.

Every record in the data is a question asked by a user on a date, and has one of these labels:
{LABEL_LIST}

The question asks for pairs of users. Describe the condition each user of a pair must meet.
- If the SAME condition applies to both users ("both users ..."), set "symmetric": true and give one role.
- If one user must meet condition A and the other user condition B, set "symmetric": false and give two roles [A, B].
A role is:
  "mode": "any" if ANY of its conditions suffices (an "or" between labels), "all" if every condition is required.
  "conditions": list of {{"label": <code>, "op": ">=" or "==", "n": <integer>}}
       "at least one X" -> op ">=", n 1;  "at least two X" -> ">=", 2;  "exactly one X" -> "==", 1;  "exactly two X" -> "==", 2.
  "date_rules": list of {{"label": <code>, "direction": "after" or "before", "date": "YYYY-MM-DD"}}
       for statements like "all instances that are a X must be after/before <date>" (empty list if none).

Example (not from the task): "list all pairs of user IDs where both users have at least one instance with a
location or entity, and all instances that are an entity for both users must be after March 3, 2023" ->
{{"symmetric": true, "roles": [{{"mode": "any", "conditions": [{{"label": "LOC", "op": ">=", "n": 1}},
{{"label": "ENTY", "op": ">=", "n": 1}}], "date_rules": [{{"label": "ENTY", "direction": "after", "date": "2023-03-03"}}]}}]}}

Question:
{{question}}

Return only the JSON object."""

SCHEMA = {"type": "OBJECT", "required": ["symmetric", "roles"], "properties": {
    "symmetric": {"type": "BOOLEAN"},
    "roles": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["mode", "conditions", "date_rules"], "properties": {
        "mode": {"type": "STRING", "enum": ["any", "all"]},
        "conditions": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["label", "op", "n"], "properties": {
            "label": {"type": "STRING", "enum": list(LABELS)}, "op": {"type": "STRING", "enum": [">=", "=="]},
            "n": {"type": "INTEGER"}}}},
        "date_rules": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["label", "direction", "date"], "properties": {
            "label": {"type": "STRING", "enum": list(LABELS)}, "direction": {"type": "STRING", "enum": ["after", "before"]},
            "date": {"type": "STRING"}}}}}}}}}


def spec_to_query(obj: dict, qid: int = 0) -> Query:
    """Validate a spec object and build a Query. Raises ValueError on anything malformed."""
    def role(r):
        if r.get("mode") not in ("any", "all"):
            raise ValueError(f"bad mode {r.get('mode')!r}")
        atoms = []
        for c in r.get("conditions", []):
            if c["label"] not in LABELS or c["op"] not in (">=", "==") or int(c["n"]) < 0:
                raise ValueError(f"bad condition {c}")
            atoms.append(Atom(c["label"], c["op"], int(c["n"])))
        if not atoms:
            raise ValueError("role without conditions")
        drs = []
        for d in r.get("date_rules", []):
            if d["label"] not in LABELS or d["direction"] not in ("after", "before"):
                raise ValueError(f"bad date rule {d}")
            drs.append(DateRule(d["label"], d["direction"], date.fromisoformat(d["date"])))
        return Role(r["mode"], tuple(atoms), tuple(drs))
    roles = obj.get("roles") or []
    if obj.get("symmetric") is True:
        if len(roles) != 1:
            raise ValueError("symmetric spec must have exactly one role")
        return Query(qid, role(roles[0]))
    if obj.get("symmetric") is False:
        if len(roles) != 2:
            raise ValueError("asymmetric spec must have exactly two roles")
        return Query(qid, role(roles[0]), role(roles[1]))
    raise ValueError("missing 'symmetric'")


def interpret(question: str, model: str, usage: llm.Usage, attempts: int = 2):
    """Returns (Query or None, raw text, error or None)."""
    err, text = None, ""
    for _ in range(attempts):
        text, _ = llm.generate(model, PROMPT.replace("{question}", question), schema=SCHEMA, usage=usage)
        try:
            return spec_to_query(json.loads(text)), text, None
        except Exception as e:                      # malformed spec: one retry, then fail the run
            err = repr(e)
    return None, text, err


def canonical(q: Query):
    """Order-insensitive form for comparing an interpreted spec with the hand-written one."""
    def r(role):
        if role is None:
            return None
        atoms = tuple(sorted((a.label, a.op, a.n) for a in role.atoms))
        mode = "all" if len(atoms) == 1 else role.mode         # one condition: any == all
        return (mode, atoms, tuple(sorted((d.label, d.direction, d.when) for d in role.date_rules)))
    if q.b is None:
        return ("sym", r(q.a))
    return ("asym",) + tuple(sorted([r(q.a), r(q.b)], key=repr))
