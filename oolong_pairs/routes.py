"""Rule-based route generator: minimal proof of concept.

    R_t = G_rule(z_t, L_R; k)        generator: view -> at most k concrete candidate routes, ranked
    r_t = mu(z_t, R_t, C)            controller: picks one supplied candidate, changes nothing
    X_{t+1} = execute(X_t, r_t)      runtime: runs it against cached model outputs / deterministic code

A route is r = (g, sigma, theta, L): operation, scope, parameters, limits.
Four templates: ClassifyBatch, VerifyRecords, AggregateUsers, ConstructPairs.

Division of labour (deliberately simple):
  * the GENERATOR decides what is applicable, on which records/users, with which model, at what
    size and cost, and in what preference order - and says why;
  * the CONTROLLER takes the first candidate that the contract admits (budget, completion reserve,
    step limit). It never builds, re-scopes or re-parameterises a route.
Because the ranking is the generator's, the generator IS the policy; the controller is a contract check.

Nothing in this module reads gold labels. Model outputs come from a cache of real predictions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Sequence
from .queries import Query, Semantics, construct_pairs
from .records import FAIL, LABELS
from .state import LabelState

OPS = ("ClassifyBatch", "VerifyRecords", "AggregateUsers", "ConstructPairs")


@dataclass(frozen=True)
class Route:
    g: str                      # operation template
    sigma: tuple                # scope: record ids (classify/verify) or user ids (aggregate); () = whole workspace
    theta: tuple                # parameters, e.g. (("model", "cheap"),) or (("mode", "final"),)
    L: tuple                    # limits, e.g. (("max_cost", 25.0), ("max_records", 25))
    est_cost: float
    rule: str                   # which rule produced it
    reason: str                 # why it is applicable in this state
    labels_new: int = 0         # how many still-unclassified records this route will label (declared by the generator)

    @property
    def signature(self):
        return (self.g, self.sigma, self.theta)

    def param(self, key, default=None):
        return dict(self.theta).get(key, default)

    def short(self) -> str:
        th = ", ".join(f"{k}={v}" for k, v in self.theta)
        unit = "users" if self.g == "AggregateUsers" else "records"
        scope = "all" if not self.sigma else f"{len(self.sigma)} {unit}"
        return f"{self.g}({scope}; {th}) cost={self.est_cost:g}"


@dataclass(frozen=True)
class Contract:
    budget: float                       # B: cost units
    max_steps: int = 10 ** 9            # tau: step limit (a stand-in for a deadline; latency is not measured)
    # A (assurance / completion): every record classified, summaries current, final pairs emitted.


@dataclass
class Costs:
    cheap: float = 1.0                  # cost of one record with the cheap model  (unit of account)
    strong: float = 10.0                # cost of one record with the strong model (ASSUMED ratio, configurable)

    def of(self, model: str) -> float:
        return self.cheap if model == "cheap" else self.strong


class Workspace:
    """Persistent state X_t. Labels are authoritative; user summaries are derived and can be stale."""

    def __init__(self, q: Query, users: Sequence[int], dates, texts: Sequence[str], sem: Semantics = Semantics()):
        self.q, self.sem = q, sem
        self.users, self.dates, self.texts = list(users), list(dates), list(texts)
        n = len(self.users)
        self.labels: list[Optional[str]] = [None] * n       # None = not yet classified
        self.conf: list[float] = [0.0] * n
        self.source: list[Optional[str]] = [None] * n       # which model produced the current label
        self.verified: set[int] = set()
        self.summaries: Optional[LabelState] = None         # per-user counts/eligibility (derived)
        self.stale: dict[int, str] = {}                     # record -> label not yet folded into summaries
        self.pairs: Optional[set] = None                    # final answer
        self.spent = 0.0
        self.steps = 0
        self.calls = {"cheap": 0, "strong": 0}              # records sent to each model

    # ---- facts the generator is allowed to see ------------------------------------------------
    @property
    def pending(self) -> list[int]:
        return [i for i, l in enumerate(self.labels) if l is None]

    @property
    def stale_users(self) -> list[int]:
        return sorted({self.users[i] for i in self.stale})

    @property
    def summaries_current(self) -> bool:
        return self.summaries is not None and not self.stale

    def view(self, contract: Contract) -> dict:
        """z_t: the compact decision view. No record text, no gold."""
        return {
            "records": len(self.labels), "pending": len(self.pending),
            "labelled_cheap": sum(s == "cheap" for s in self.source),
            "labelled_strong": sum(s == "strong" for s in self.source),
            "verified": len(self.verified),
            "summaries": "none" if self.summaries is None else ("current" if not self.stale else f"stale for {len(self.stale_users)} users"),
            "final_pairs": "no" if self.pairs is None else f"yes ({len(self.pairs)})",
            "budget_left": contract.budget - self.spent, "steps_left": contract.max_steps - self.steps,
        }


# ================================ the generator ===============================================
def generate_routes(ws: Workspace, contract: Contract, costs: Costs, k: int = 4,
                    classify_batch: int = 25, verify_batch: int = 5):
    """G_rule. Returns (ranked candidate routes, notes on rules that produced nothing).

    Candidates are built directly from the state - no enumeration of a route space - and only if
    they are admissible (affordable while keeping the reserve needed to finish classification).
    Ranking = order of the returned list.
    """
    assert k >= len(OPS)
    out: list[Route] = []
    notes: list[str] = []
    left = contract.budget - ws.spent
    pending = ws.pending

    def add(r: Route):
        if len(out) < k and r.signature not in {x.signature for x in out}:
            out.append(r)

    # ---- R1: adaptive classification ---------------------------------------------------------
    if pending:
        for model in ("cheap", "strong"):                      # cheapest configuration first
            c = costs.of(model)
            # largest batch that still leaves enough to classify the rest with the cheap model
            b = min(classify_batch, len(pending))
            while b > 0 and b * c + (len(pending) - b) * costs.cheap > left + 1e-9:
                b -= 1
            if b > 0:
                why = (f"{len(pending)} records unclassified; batch {b} with {model} model fits the budget "
                       f"and leaves the reserve to classify the other {len(pending) - b}")
                if model == "strong":
                    why += " (alternative: these records would need no later verification)"
                add(Route("ClassifyBatch", tuple(pending[:b]), (("model", model),),
                          (("max_cost", b * c), ("max_records", b)), b * c, "R1", why, labels_new=b))
            else:
                notes.append(f"R1/{model}: no admissible batch - budget left {left:g} cannot pay for it and still give "
                             f"the other pending records a first label" + ("; the contract cannot be met" if model == "cheap" else ""))
    else:
        notes.append("R1: nothing to classify")

    # ---- R3: demand-driven aggregation -------------------------------------------------------
    if pending:
        notes.append("R3: summaries not needed yet (classification still in progress)")
    elif ws.summaries is None:
        add(Route("AggregateUsers", (), (("mode", "full"),), (("max_cost", 0.0),), 0.0, "R3",
                  "all records classified and no user summaries exist; verification targeting and pair construction both need them"))
    elif ws.stale:
        su = ws.stale_users
        add(Route("AggregateUsers", tuple(su), (("mode", "incremental"),), (("max_cost", 0.0),), 0.0, "R3",
                  f"{len(ws.stale)} labels changed since the last aggregation; refresh only the {len(su)} affected users"))
    else:
        notes.append("R3: summaries are current, nothing to recompute")

    # ---- R2: impact-aware verification -------------------------------------------------------
    if pending:
        notes.append("R2: waits until every record has a first label")
    elif not ws.summaries_current:
        notes.append("R2: blocked - impact needs current user summaries (R3 must run first)")
    else:
        affordable = int((left + 1e-9) // costs.strong)
        cand = [i for i in range(len(ws.labels)) if i not in ws.verified and ws.source[i] == "cheap"]
        pr = {i: (1.0 - ws.conf[i]) * ws.summaries.impact(i) for i in cand}
        live = sorted((i for i in cand if pr[i] > 0), key=lambda i: (-pr[i], ws.conf[i], i))
        if not cand:
            notes.append("R2: no cheap-model labels left to verify")
        elif not live:
            notes.append(f"R2: all {len(cand)} unverified records have zero single-record impact on the answer "
                         "- no verification proposed (heuristic stop, not a proof)")
        elif affordable == 0:
            notes.append(f"R2: {len(live)} records have non-zero priority but the budget left ({left:g}) "
                         f"cannot pay for one strong call ({costs.strong:g})")
        else:
            m = min(verify_batch, affordable, len(live))
            top = live[:m]
            add(Route("VerifyRecords", tuple(top), (("model", "strong"),),
                      (("max_cost", m * costs.strong), ("max_records", m)), m * costs.strong, "R2",
                      f"{len(live)} of {len(cand)} unverified records could change the answer; re-check the top {m} by "
                      f"(1-confidence) x impact, priorities {', '.join(f'{pr[i]:.2f}' for i in top[:5])}"
                      + (" ..." if m > 5 else "")))

    # ---- R4: demand-driven pair construction -------------------------------------------------
    if pending:
        notes.append("R4: no final answer possible before classification is complete; "
                     "no provisional pair set is requested by anything")
    elif not ws.summaries_current:
        notes.append("R4: blocked - summaries are not current")
    elif ws.pairs is not None:
        notes.append("R4: final pairs already constructed")
    else:
        add(Route("ConstructPairs", (), (("mode", "final"),), (("max_cost", 0.0),), 0.0, "R4",
                  "every record is classified and summaries are current; the complete pair set can be emitted"))
    assert len(out) <= k
    return out, notes


# ================================ the controller ==============================================
def select(ws: Workspace, routes: Sequence[Route], contract: Contract, costs: Costs):
    """mu: the first candidate the contract admits. Returns (route or None, explanation).

    Admission is operation-independent contract arithmetic: the route must fit the budget left
    after reserving what is needed to give every still-unclassified record a (cheap) label, and a
    step must remain. The controller does not look at what kind of operation a route is."""
    left = contract.budget - ws.spent
    if contract.max_steps - ws.steps <= 0:
        return None, "step limit reached"
    rejected = []
    for rank, r in enumerate(routes, 1):
        reserve = max(0, len(ws.pending) - r.labels_new) * costs.cheap   # uses only fields the route declares
        if r.est_cost + reserve <= left + 1e-9:
            why = f"candidate #{rank} is the highest-ranked route the contract admits (cost {r.est_cost:g}, budget left {left:g}"
            why += f", reserve {reserve:g})" if reserve else ")"
            if rejected:
                why += "; rejected: " + "; ".join(rejected)
            return r, why
        rejected.append(f"#{rank} needs {r.est_cost + reserve:g} > {left:g}")
    if not routes:
        return None, "the generator proposes nothing: " + ("the task is complete" if ws.pairs is not None else "no admissible route exists")
    return None, "no candidate fits the contract: " + "; ".join(rejected)


# ================================ the runtime =================================================
def execute(ws: Workspace, r: Route, cache: dict, costs: Costs) -> str:
    """Run one route. `cache[model] = (labels, confidences)` holds real cached predictions.
    Returns a one-line description of what changed."""
    ws.steps += 1
    if r.g == "ClassifyBatch":
        model = r.param("model"); labels, conf = cache[model]
        for i in r.sigma:
            assert ws.labels[i] is None
            ws.labels[i], ws.conf[i], ws.source[i] = labels[i], conf[i], model
        ws.spent += len(r.sigma) * costs.of(model); ws.calls[model] += len(r.sigma)
        assert len(r.sigma) * costs.of(model) <= dict(r.L)["max_cost"] + 1e-9
        return f"{len(r.sigma)} records labelled by the {model} model"
    if r.g == "VerifyRecords":
        model = r.param("model"); labels, _ = cache[model]
        changed = []
        for i in r.sigma:
            ws.verified.add(i)
            new = labels[i]
            if new != FAIL and new != ws.labels[i]:           # a failed verification changes nothing
                changed.append((i, ws.labels[i], new))
                ws.labels[i], ws.source[i] = new, model
                ws.stale[i] = new                             # summaries are now out of date for this user
            elif new != FAIL:
                ws.source[i] = model
        ws.spent += len(r.sigma) * costs.of(model); ws.calls[model] += len(r.sigma)
        return (f"{len(r.sigma)} records re-checked by the {model} model; {len(changed)} labels changed"
                + (": " + ", ".join(f"#{i} {a}->{b}" for i, a, b in changed[:6]) + (" ..." if len(changed) > 6 else "") if changed else "")
                + (f"; summaries now stale for {len(ws.stale_users)} users" if changed else "; summaries still current"))
    if r.g == "AggregateUsers":
        if r.param("mode") == "full":
            ws.summaries = LabelState(ws.q, ws.users, ws.dates, ws.labels, ws.sem); ws.stale.clear()
            n_u = len(ws.summaries.elig)
            return f"summaries built for {n_u} users; {sum(a or b for a, b in ws.summaries.elig.values())} currently satisfy a role of the query"
        before = dict(ws.summaries.elig)
        for i, lab in ws.stale.items():
            ws.summaries.set_label(i, lab)
        flipped = [u for u in r.sigma if ws.summaries.elig[u] != before[u]]
        ws.stale.clear()
        return f"{len(r.sigma)} users re-aggregated; eligibility changed for {len(flipped)} of them"
    if r.g == "ConstructPairs":
        assert ws.summaries_current and not ws.pending
        ws.pairs = construct_pairs(ws.summaries.elig)
        return f"final answer constructed: {len(ws.pairs)} unordered pairs from {sum(a or b for a, b in ws.summaries.elig.values())} eligible users"
    raise ValueError(r.g)


# ================================ the closed loop =============================================
@dataclass
class Step:
    t: int
    view: dict
    candidates: list
    notes: list
    chosen: Optional[Route]
    why: str
    effect: str = ""


def run(ws: Workspace, contract: Contract, cache: dict, costs: Costs = None, k: int = 4,
        classify_batch: int = 25, verify_batch: int = 5) -> list[Step]:
    costs = costs or Costs()
    trace: list[Step] = []
    while True:
        view = ws.view(contract)
        cands, notes = generate_routes(ws, contract, costs, k, classify_batch, verify_batch)
        chosen, why = select(ws, cands, contract, costs)
        step = Step(len(trace), view, cands, notes, chosen, why)
        trace.append(step)
        if chosen is None:
            break
        step.effect = execute(ws, chosen, cache, costs)
        assert ws.spent <= contract.budget + 1e-9
    return trace


def status(ws: Workspace) -> str:
    if ws.pairs is not None:
        return "complete"
    return "incomplete: " + (f"{len(ws.pending)} records unclassified" if ws.pending else "final pairs not constructed")
