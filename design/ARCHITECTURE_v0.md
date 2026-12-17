# Contract-guided, state-adaptive route generation: initial architecture (v0, for discussion)

3 December 2026. **Proposed, not implemented.** No code will be written until each layer below has been agreed.
Section 9 lists the decisions needed from you, in the order I suggest we take them.

## 0. Goal and scope

Generalise the OOLONG-Pairs mechanism to long-context tasks whose answer is a **deterministic function of many
uncertain intermediate values**, which come from model calls over pieces of the context. The architecture must:
- be built from reusable primitives over an explicit computation graph;
- keep **route generation**, **route selection** and **execution** as separate components with fixed interfaces, so that
  item 3 can swap only the generator (rule-based or LLM-based);
- separate **dependency tracking** ("what could this change affect?") from **semantic impact estimation** ("how much
  would the answer change, and how likely is that?").

**Out of scope for v0:**
- tasks whose answer is free text with no deterministic composition, such as summaries (they can be included later as
  a single opaque node);
- learning the rules;
- harness v2.

## 1. Layered view

```
 Task + context ──► Interpreter ──► Task spec (typed query)        [exists: queries.py interpreter]
                                        │
                       Contract ◄───────┤  (budgets, quality targets, soundness level, cadence)
                                        ▼
              ┌──────────── Computation graph G (primitives + dependency edges) ────────────┐
              │  value nodes: record fields → group summaries → predicates → combinations → answer │
              └────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
   State S = per-node (value, uncertainty, provenance, cost-to-date)   +   global spend
                                        │
        ┌───────────────────────────────┼──────────────────────────────────┐
        ▼                               ▼                                  ▼
 Dependency tracker              Impact estimator(s)                 Cost model
 (structural, exact)             (semantic, approximate)             (per primitive)
        └───────────────┬───────────────┴──────────────────┬───────────────┘
                        ▼                                  ▼
               ROUTE GENERATOR  ── candidate routes, each with predicted cost/quality ──►  ROUTE SELECTOR
               (rules; LLM in item 3)                                                     (contract check)
                                                                                                │
                                                     EXECUTOR ◄─────── chosen route step(s) ────┘
                                                        │ runs primitives, updates S, logs provenance
                                                        └──► back to tracker/estimator at the replanning cadence
```

## 2. Primitives

A primitive is a typed operation with a declared signature, a cost model, a failure model and (optionally) sensitivity
hooks. It is instantiated many times in a graph.

| primitive | signature | stochastic? | examples |
|---|---|---|---|
| Split | context → items | no | line/record parsing, chunking |
| Extract | item → field | yes or no | user ID and date (deterministic); entities (model) |
| Classify[tier] | item → label ∈ Λ, with a distribution | yes | cheap labelling of a record |
| Verify[tier] | (item, current label) → label | yes | strong re-labelling; differs from Classify only in tier and in being conditional |
| GroupAggregate | {items with key k} → summary | no | per-user counts and dates |
| Predicate | summary → bool or flags | no | role predicates such as `HUM == 1` or date rules |
| Combine | {per-group flags} → answer | no | pair construction (CROSS), counting, top-k, set union |
| Format | answer → output text | no | `(a, b)` lines |

**Hooks** (optional, per primitive; a generic fallback is to recompute):
- `delta(old_inputs, new_inputs)`: incremental update of the output.
- `alternatives(node)`: the possible values of a stochastic output, with probabilities.
- `local_sensitivity(input_change)`: the exact or bounded output change for a deterministic primitive, e.g. a count
  threshold shows which counts flip a predicate.

## 3. Computation graph G

- **Nodes are values,** and edges are the functional dependencies created by primitive instances.
- **Granularity is per item** for map-like primitives and per group for aggregations.
- **OOLONG-Pairs instance:**

```
record_label[r] ──► user_summary[u] ──► user_flags[u] ──► pair_set ──► answer
   (Classify/Verify)    (GroupAggregate)    (Predicate)       (Combine: CROSS)
   + record_date[r], record_user[r] (Extract, deterministic)
```

- **The structure is known once the task spec is interpreted.** Routes then differ in how nodes are *computed* (tier,
  batch, order, when to stop), not in which values are computed.
- Routes that change the structure, such as retrieval that prunes items, are allowed as graph rewrites (section 6).

## 4. Dependency tracking versus semantic impact estimation

These are separate components with separate guarantees.

### 4a. Dependency tracker: structural and exact

- **Input:** a set of changed or uncertain nodes.
- **Output:** the **affected set**, meaning every node reachable downstream, plus the set of primitives to re-execute.
- **Uses:**
  - incremental recomputation and cache invalidation;
  - pruning (nodes with no path to the answer are never computed);
  - scoping which nodes an estimator needs to examine.
- **Guarantee:** if a node is not in the affected set, it cannot change.
- **What it does not say:** reachability says nothing about *whether* or *how much* the answer changes.
  - In OOLONG-Pairs, every record label reaches the answer.
  - Yet in the replay, 50% of the records chosen by confidence ordering had zero effect on the answer.

### 4b. Impact estimator: semantic, approximate, layered

Impact needs three things that dependency does not supply:
1. **An alternative-value model** at the source node: which values are possible, and how likely each is.
2. **Propagation through the actual functions,** including masking: thresholds, `== n`, saturation, or another
   group's flags that make a change irrelevant.
3. **An answer-space distance** tied to the task metric: symmetric difference of pair sets for set-F1, absolute error
   for counts, 0/1 for exact match.

Proposed estimator levels, each declaring what a zero result guarantees:

| level | estimates | zero implies | cost | status |
|---|---|---|---|---|
| I0 structural fan-out | size of the affected set | nothing about the answer | trivial | proposed |
| I1 single-node counterfactual | max over alternatives of Δanswer, others held fixed | no **single** change matters | cheap with hooks | **this is our current w_r** |
| I2 group-joint counterfactual | max over joint alternatives of all uncertain inputs of one aggregation node | no change confined to that group matters | exponential in the group's uncertain inputs; bounded by a top-k or a cap | proposed. The replay shows that it would have caught all 12 stop failures. |
| I3 expected net value | Σ over alternatives of P(alt)·Δanswer, with verifier reliability: E[fix] − E[break] | the expected gain is ≤ 0 | needs calibrated probabilities | proposed. Motivated by the ~20% breaks. |
| I4 sampled | Monte Carlo over joint alternatives across groups | statistical only | high | for primitives without hooks |

- **Priority** for a refinement action is impact per cost (`impact / cost(action)`), where the level of impact is chosen by the contract.
- **Stop conditions** must cite the estimator level. "I1 = 0 everywhere" is a heuristic stop; "I2 = 0 for every
  group" is sound for changes confined to single groups; full soundness needs cross-group reasoning.

### 4c. How they interact

1. After an execution step, the tracker computes the affected set.
2. Only the impact estimates of nodes whose *inputs to the estimator* changed are recomputed. In OOLONG-Pairs these are
   the same user's records plus the global class counts.
3. This makes state adaptivity affordable, but not free. The replay suggests its value is small when the state moves
   slowly, so replanning cadence is a contract parameter, not a constant.

## 5. State S

Each node holds:
- its current value;
- an uncertainty representation (an alternative set with probabilities);
- provenance (which primitive, tier, call, and whether it was verified);
- cost spent on it;
- a dirty flag.

The global state holds the spend per resource. The state never holds gold. The gold-isolation tests carry over.

## 6. Routes, generation, selection, execution

**Route.** `r = (G', σ, θ, L, π)`:
- G′ is a graph, possibly rewritten from G;
- σ binds primitives to implementations: model tier and batch size;
- θ holds thresholds;
- L holds limits;
- π is the **refinement policy**: which nodes to refine, in what order, at which estimator level, with what
  cadence and what stop rule.

Our current route is the special case in which π is "verify records by (1 − c)·I1, recompute every round, stop at
I1 = 0, or fall back".

**Generator** (rule-based in our method). Rules are typed rewrites over (task spec, state summary, contract). They emit
ranked candidate routes with predicted cost and quality. Examples generalising R1–R4:

| rule | condition | effect |
|---|---|---|
| G-batch (R1) | many map-like nodes, a per-call overhead | choose a batch size |
| G-refine (R2) | estimated I(n)/cost above threshold | add Verify on node n |
| G-group-refine (new) | I1 = 0 but I2 > 0 for a group | verify that group's uncertain inputs jointly |
| G-reliability (new) | verifier break rate known | rank by I3 instead of I1 |
| G-prune | node not in the affected set of the answer | drop it |
| G-stop | contract soundness level met | stop refinement |
| G-deterministic (R3/R4) | an aggregation or combine node | execute in code, never by model |

**Selector.**
- Picks the first contract-admissible candidate, or the highest predicted utility under the contract.
- It is model-free and identical across generators.
- It records why every rejected candidate was rejected.

**Executor.**
- Runs the chosen step or steps and updates S.
- Logs full provenance (untruncated, which fixes audit item 1.5).
- Calls back into generation at the cadence the contract specifies.

**Item-3 interface.** Generator(task spec, state summary, contract, primitive catalogue) → list of candidate routes.
Only this function is swapped. The LLM generator's own tokens, latency and failures are charged to its route.

## 7. Contracts

A contract is a declarative object checked by the selector:
- **resource budgets:** verifications, tokens, money at a stated reference price, wall-clock;
- **quality targets:** e.g. residual estimated impact ≤ ε;
- **soundness level** of the stop: I1, I2 or I3;
- **replanning cadence:** every k actions, or when the estimated state change exceeds δ;
- **invariants:** no gold access; deterministic aggregation; output format;
- **failure handling:** a failed verification spends budget and keeps the current value.

## 8. Generalisation checks (paper exercise before any code)

| task | graph | where dependency ≠ impact |
|---|---|---|
| OOLONG-Pairs | record → user summary → flags → CROSS | `== n` predicates, redundant support, class-count masking |
| OOLONG-synth counting | record → global count → answer | every label reaches the count; impact is ±1 per label, but the metric 0.75^|err| is non-linear, so impact depends on the current error |
| Most-frequent label | record → counts → argmax | a label change matters only near a tie: high dependency, mostly zero impact |
| Table join / filter questions | row fields → filter → join → aggregate | the join key determines reachability; filter thresholds mask |

**Proposal:** before implementation, write graph specs for these four and check that the primitive catalogue and the
estimator levels cover them without task-specific code outside the primitives' hooks.

## 9. Decisions for you, in suggested order

1. **Scope of task family.** Is "deterministic composition over uncertain item-level values" the right scope, with
   opaque free-text nodes deferred?
2. **Primitive catalogue.** Are the eight primitives sufficient? Should Retrieve (pruning items before classification) be in v1?
3. **Node granularity and uncertainty.** Should uncertainty be the top-k labels with probabilities, or a full
   distribution? Should we calibrate confidence, which I3 needs, from cached data only?
4. **Impact levels.** Should v1 include I1, I2 and I3, or only I1 and I2? Should I2 be capped by a maximum joint size?
5. **Answer-space distance.** Should impact always be measured in the task metric (here, pair-set symmetric difference
   rather than F1), or in a metric-agnostic distance?
6. **Replanning cadence.** Should it be fixed per contract, or triggered by estimated state change?
7. **Rule language.** Should rules be plain Python predicates over a state summary, or a small declarative
   rewrite language that an LLM generator could also emit? The second choice makes item 3 cleaner.
8. **Contract soundness.** Should a contract be allowed to require a sound stop (I2 or stronger), and what happens
   when that is unaffordable?

**Suggested sequence:** agree items 1–3 (the graph model) first. Then agree items 4–5 (impact), then items 6–8
(generator and selector). Then implement, offline first: replay on the cached OOLONG-Pairs labels, where the
existing results must be reproduced exactly as a regression test.
