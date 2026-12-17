# Rule-based route generator: proof of concept

13 November 2026. Code: `oolong_pairs/routes.py` (about 300 lines), `scripts/run_routes.py`,
`tests/test_routes.py`. Full traces are in `traces/`.

## The short answer

**What does the generator generate?** At every step it reads a small summary of the execution state
and writes out at most *k* concrete routes: an operation, the exact records or users it applies to,
the model, a cost limit, and a sentence saying why the route is applicable now. It also says which
rules produced nothing and why.

**How does it adapt?** The candidates are a function of the state. The same four rules give
different routes when records are unclassified, when summaries are out of date, when some labels
could still change the answer, and when the budget runs low.

**Why is that useful?** On the three contexts tested, deciding *which records to re-check* from the
current state, instead of from a plan fixed in advance, gave higher pair-F1 at small budgets and the
same pair-F1 at roughly half the spend when the budget was generous.

**The limit of the claim.** The benefit measured here comes from one rule (verification targeting)
and its stopping behaviour. The other three rules make the loop correct and readable; they are not
shown to add performance.

## The mechanism

```
R_t = G_rule(z_t, L_R; k)     generator   state view  ->  ranked candidate routes
r_t = mu(z_t, R_t, C)         controller  takes the first candidate the contract admits
X_t+1 = execute(X_t, r_t)     runtime     cached model outputs or deterministic code
```

A route is `r = (g, sigma, theta, L)`: operation, scope, parameters, limits.

**What the generator sees (`z_t`).** Counts only: records, unclassified, labelled by each model,
verified, whether user summaries are current, whether the final answer exists, budget left. It
never sees gold labels.

**The four rules.**

| Rule | Fires when | What it instantiates | Blocked when |
|---|---|---|---|
| R1 `ClassifyBatch` | records are unclassified | next batch, once per model, sized so the rest can still get a first label | nothing is pending, or the budget cannot cover it |
| R3 `AggregateUsers` | classification is complete and summaries are missing or out of date | a full build once, afterwards only the users whose labels changed | summaries are current, or classification is still running |
| R2 `VerifyRecords` | summaries are current and some cheap label could change the answer | the top records by (1 − confidence) × impact, with the strong model | summaries are stale, every remaining impact is zero, or one strong call is unaffordable |
| R4 `ConstructPairs` | every record is classified and summaries are current | final enumeration of all pairs | anything is pending or stale, or the answer already exists |

*Impact* of a record is the number of answer pairs that would change if its label were replaced,
computed from the current user summaries. That is why R2 needs R3 to have run first.

**The controller.** It walks the ranked list and takes the first route that fits the contract:
its cost plus the reserve needed to give every unclassified record a first label must not exceed the
budget left. It does not look at the operation type and never changes a route.

**An honest note on the split.** Because the ranking is the generator's, the generator is the
policy. In all 12,002 steps of the real-data runs the controller selected candidate #1 and rejected
nothing, since the generator only emits admissible routes. The controller is a contract check and a
safety backstop, which is what was asked for; it is not a second decision-maker.

## Annotated trace 1: toy scenario (illustrative, not benchmark data)

Query: all pairs of users who each asked at least one location question. Cheap model costs 1 per
record, strong model 5. Budget 18: enough for 8 cheap labels and 2 strong re-checks.

| id | user | cheap label | confidence | question | truth |
|---|---|---|---|---|---|
| 0 | U1 | LOC | 0.96 | Where is the Eiffel Tower located? | correct |
| 1 | U1 | ENTY | 0.55 | Where is Machu Picchu? | **wrong**, but U1 already has a location |
| 2 | U2 | HUM | 0.94 | Who wrote Hamlet? | correct |
| 3 | U2 | ENTY | 0.70 | Which city contains the Colosseum? | **wrong**, U2 is missing from the answer |
| 4 | U3 | LOC | 0.91 | Where is Petra? | correct |
| 5 | U3 | NUM | 0.97 | How tall is Mount Everest? | correct |
| 6 | U4 | ABBR | 0.99 | What does NASA stand for? | correct |
| 7 | U4 | LOC | 0.60 | Where did the expression OK come from? | **wrong**, U4 is wrongly in the answer |

| Step | Generator proposes (in order) | Selected | What changed | Comment |
|---|---|---|---|---|
| 0 | Classify 8 with cheap (cost 8); Classify 2 with strong (cost 10) | cheap | 8 labels | The strong alternative is sized to 2 records: any more and the other 6 could not be labelled. R2, R3, R4 not applicable yet. |
| 1 | Aggregate all users | it | summaries for 4 users | R2 and R4 are blocked until summaries exist, so this is the only candidate. |
| 2 | Verify record 3 (priority 0.90); Construct final pairs | Verify | #3 ENTY→LOC | Record 1 has the lowest confidence but impact 0. Record 3: 0.30 × 3 pairs. |
| 3 | Aggregate user U2 only | it | U2 becomes eligible | Demand-driven: one user refreshed, not four. |
| 4 | Verify record 7 (priority 1.20); Construct final pairs | Verify | #7 LOC→DESC | Record 7's impact rose from 2 to 3 pairs because U2 is now eligible. The candidates changed because the state changed. |
| 5 | Aggregate user U4 only | it | U4 no longer eligible | |
| 6 | Construct final pairs | it | (U1,U2), (U1,U3), (U2,U3) | R2 reports 3 records with non-zero priority but no budget for a strong call. |
| 7 | nothing | stop | | Task complete. |

Result: pair-F1 **1.00** with 2 re-checks. A confidence-only cascade with the same 2 re-checks picks
records 1 and 7 and gets **0.50**. Cheap labels alone give 0.33.

With a generous budget (100) the same rules spend 33 and stop: after 5 re-checks no remaining record
can change the answer. Record 1 is still wrong and is deliberately left alone.

## Annotated trace 2: real OOLONG-Pairs context

Context length 16,384 (388 records, 110 users), official query 1, cached real predictions from
`gemini-3.5-flash-lite` (cheap) and `gemini-4-argon` (strong). Budget 778 = one cheap pass plus 39
strong re-checks at an assumed cost ratio of 10. Query 1 was chosen before looking at its result.

| Steps | Generator proposes | Selected | What changed |
|---|---|---|---|
| 0–15 | Classify 25 with cheap; Classify 25 with strong (alternative) | cheap, 16 times | 388 records labelled, budget left 390 |
| 16 | Aggregate all users | it | summaries for 110 users, 57 eligible |
| 17 | Verify [337, 259, 280, 65, 269], priorities 14.0, 11.4, 11.2, 8.6, 8.6; Construct final | Verify | 1 label changed (#337 LOC→DESC) |
| 18 | Aggregate user 37668 only | it | that user's eligibility changed |
| 19–28 | Verify the next top 5 (priorities fall from 8.4 to 2.8), with an incremental aggregation whenever a label changed | Verify ×7, Aggregate ×3 | 39 records re-checked in total |
| 29 | Construct final pairs | it | 1,540 pairs from 56 eligible users |
| 30 | nothing | stop | 64 records still have non-zero priority; no budget left |

At step 17 the generator reports that only 103 of the 388 records could change the answer at all.
That is the information a confidence-only plan does not have.

Result for this query: pair-F1 0.965 (precision 1.000, recall 0.932). The confidence cascade with
the same budget also gets 0.965, and cheap labels alone 0.948. On this query the two methods tie.
On query 13 (an exact-count query, same context and budget) the loop gets 0.728 against 0.694 for
the cascade. Single queries vary, so the table below averages all 20.

With an unlimited budget on query 1 the loop stops by itself after 103 re-checks (cost 1,418) with
the same 0.965; the strong model on everything costs 3,880.

## Where the value is

Mean pair-F1 over the 20 official queries. Budget = one cheap pass + *f* × N strong re-checks.
The confidence cascade is a fixed plan: cheap labels, then re-check the least confident records.

| Context | f | Cascade F1 | Generator F1 | Cascade re-checks | Generator re-checks |
|---|---|---|---|---|---|
| 8,192 (188 records) | 0.05 | 0.878 | 0.860 | 9 | 9 |
| | 0.10 | 0.858 | 0.865 | 19 | 19 |
| | 0.30 | 0.866 | 0.866 | 56 | 53 |
| | 1.00 | 0.867 | 0.866 | 188 | 91 |
| 16,384 (388 records) | 0.05 | 0.816 | 0.824 | 19 | 19 |
| | 0.10 | 0.812 | 0.865 | 39 | 39 |
| | 0.30 | 0.877 | 0.918 | 116 | 111 |
| | 1.00 | 0.927 | 0.927 | 388 | 191 |
| 32,768 (787 records) | 0.05 | 0.784 | 0.807 | 39 | 39 |
| | 0.10 | 0.805 | 0.851 | 79 | 79 |
| | 0.30 | 0.856 | 0.893 | 236 | 223 |
| | 1.00 | 0.905 | 0.900 | 787 | 382 |

Reference points: cheap model on everything 0.837 / 0.805 / 0.785; strong model on everything
0.867 / 0.927 / 0.905.

Two readings:

- **Constrained budget.** At 10% the generator is ahead on all three contexts (mean 0.860 against
  0.825). It is not ahead everywhere: at 5% on the smallest context it is behind (0.860 against 0.878).
- **Generous budget.** The generator stops after re-checking about 49% of the records and reaches
  the same quality within 0.005 (it is 0.005 lower on the largest context). It never needs the
  strong model on the other half.

These numbers repeat the replay pilot inside the loop; they are not new evidence.

## Demonstrated and not demonstrated

**Demonstrated (by running code, on cached real predictions for three contexts):**

- The generator produces concrete, admissible routes with scope, model, limits and a reason, at most
  *k* per step, and the set changes with the state. 14 new tests pass (40 in the project), including admissibility of every
  candidate at every step and equality of incremental and from-scratch aggregation.
- State-dependent verification scope improves pair-F1 over a confidence-only fixed plan at 10% and
  30% budgets on these contexts, and halves strong-model use at a generous budget.
- Aggregation runs only when needed and only for affected users (about 25 aggregations touching 264
  user summaries in total on the largest context, against 231 users rebuilt after every batch).
- A budget too small for a first label on every record is refused at step 0 with nothing spent.

**Not demonstrated:**

- *Any advantage on untouched data.* All three contexts were already seen in the replay pilot. The
  65,536 and 131,072 contexts remain the holdout and were not used here.
- *Adaptive batching (R1).* Predictions were cached at batch size 25, so batch size cannot affect
  quality here. R1 only shrinks a batch to fit the budget.
- *Choosing between models at classification time.* The strong-model alternative was generated at
  every classification step and never selected in 12,002 steps.
- *Provisional pair construction (R4).* Nothing requests it, so it is never generated.
- *Real cost and latency.* The cost ratio of 10 is an assumption (prices for these two models were
  not found), verification reuses batched predictions, and no time was measured.
- *Value beyond an ordinary scheduler.* This loop could be written as a fixed four-phase pipeline
  whose verification phase orders records by impact. What the generator form adds is transparency
  (explicit candidates, reasons, admissibility by construction), not extra accuracy. The comparison
  against a strong static-catalogue scheduler has not been built.
- *Completeness of the early stop.* Zero single-record impact is a heuristic; joint corrections can
  still change exact-count answers.
- *Live execution.* Nothing was called live; the loop replays a cache.

## Running it

```
python scripts/run_routes.py --toy
python scripts/run_routes.py --data data --labels labels --len 16384 --query 1 --verify-frac 0.10
python scripts/run_routes.py --data data --labels labels --compare --lens 8192 16384 32768
python -m pytest -q tests/test_routes.py
```

Add `--full` to print every step. Do not pass 65536 or 131072 to `--compare` until the holdout
replay in `PREREGISTRATION.md` has been run.
