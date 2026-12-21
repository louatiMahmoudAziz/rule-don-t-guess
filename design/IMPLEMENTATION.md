# Contract-guided control for long-context tasks

The first implementation targets deterministic answers built from uncertain per-record labels.
Run every command from the repository root with Python 3.11 or newer. The runtime uses the
standard library. Tests require pytest. Use a fresh output filename for each trace or comparison.

## Try the joint correction example

```sh
python -m rdg --trace traces/demo.json
python -m rdg --contract examples/joint.json
```

The first command returns `(1, 2)`. Query 11 needs one user with both an entity and an
abbreviation and a partner with exactly one entity. User 1 begins with three entity labels.
Correcting either of two misclassifications leaves the count at two. Correcting both brings
it to one. No individual change can create a pair in the starting state.

The second command intentionally abstains with exit code 2. Its three verifications refine user 1,
but a change within user 2 could still remove the pair. The contract requires zero residual
within-group sensitivity. A run with no residual target can return a best-effort answer here.

## Execution

1. [The task interpreter](../rdg/tasks.py) accepts a typed query. It uses the pilot's parser,
   declarative pair queries and format definitions. A custom task supplies its own aggregation,
   predicate, combination, distance, formatting and optional local sensitivity function.
2. [The graph](../rdg/graph.py) indexes extracted items by key. The fixed layers are Split,
   Extract, Classify, GroupAggregate, Predicate, Combine and Format. Verify updates a classification
   node. Downstream reachability is structural. A changed label invalidates its group's cached
   transitions. The shared reducer recomputes once per changed batch. Pair answers use eligibility
   flags and counts until the user requests formatted pairs.
3. [The estimators](../rdg/impact.py) evaluate possible answer changes against the current state.
   [The generator](../rdg/routes.py) proposes a ranked set of exact next batches or a stop.
   Initial classification is shared by all policies. Verification uses either adaptive priorities,
   frozen initial priorities, a seeded random permutation, confidence order or a model proposal.
4. The selector recomputes the reservation from the backend tariff, holds back enough for remaining
   initial classifications and admits the first valid candidate. Each rejected candidate has a reason.
   The model can only propose lists of pending integer ids. It cannot supply executable code or set prices.
5. [The executor](../rdg/engine.py) records observations, provenance, estimates, charges,
   refreshed group keys and planning and execution times. `Session.advance(n)` advances to an
   absolute verification checkpoint. `Session.run()` returns the final status and output.
   The generator sees no record text, future verification labels or reference answers.

## Supported tasks

| Query | Composition | Distance |
| --- | --- | --- |
| `pairs:1` through `pairs:20` | Per-user counts and dates, role predicates, unordered pairs | Pair-set symmetric difference |
| `count:HUM` | Sum of matching records across groups | Absolute count difference |
| `mode` | Label histogram and argmax, ties in declared label order | 0 or 1 |
| `join:LOC` | Filter matching rows, join on key and sum weights | Absolute difference |

The count and join queries accept any declared label. For a join pass `--table weights.json`
with a JSON object such as `{"1": 7, "2": 3}`. Unmatched keys contribute zero.
The supplied adapters use the six TREC classes. An application can pass its own `Task` and
`Item` values to `Graph`. The interpreter supports explicit query specifications.
Open-ended interpretation, retrieval rewrites and free-text synthesis remain outside this version.

## Contracts and stopping

A JSON contract requires `verifications`, the maximum number of records sent for rechecking.
`batch` (default 1) sets the maximum verification batch before replanning. `classify_batch`
(default 32) limits initial batches. Smaller candidate batches allow tighter budgets.
Use `max_tokens`, `max_micros` (reference microdollars), `max_calls`, `max_steps` (executed
model batches) and `seconds` as needed. Calls made by the model planner consume the same
token, call and monetary budgets. Deterministic code consumes elapsed time.

The deadline is checked at action boundaries, passed to the HTTP client and checked before returning.
It cannot preempt CPU work or guarantee cancellation inside a remote server. The live adapter reserves
a configured maximum token count per call. A server reporting more produces a failed run and records
the overrun. Keep the configured bound consistent with the actual server limit.

`level` selects the estimator. `max_residual` is an optional threshold in the selected estimator's
units over the remaining unverified items. It never certifies the correctness of model labels.
A missing threshold allows best-effort completion. `fallback: true` fills spare verification
slots in confidence order. Unresolved classification failures cause abstention. Failed
verifications consume their attempt, retain the previous value and prevent strict completion.

| Level | Calculation | Interpreting a zero |
| --- | --- | --- |
| I0 | Number of reachable downstream nodes | No downstream dependency |
| I1 (default) | Maximum distance for one replacement | No individual replacement changes the current answer |
| I2 | Maximum over the Cartesian product within each group | No single-group replacement changes the answer if every group was enumerated |
| I3 | Fix probability times expected change less the worst-case weighted loss from breaking a correct label | No positive estimated net gain under that reliability model |
| I4 | Mean marginal change across seeded samples of other labels | No change observed in those samples |

I2 limits enumeration to `joint_cap` combinations per group (default 1,296). Capped groups
are counted, the full residual becomes unknown and a required target cannot pass on that basis.
I3 requires explicit `fix_rate` and `break_rate`. I3 and I4 require per-label probability vectors.
The historical cache only contains scalar confidences. The implementation refuses to invent
the missing distribution. I4 draws `samples` joint worlds (default 64) using independent
categorical marginals. Model-reported probabilities have no assumed calibration guarantee.

For the default I1 rule the priority is `(1 - confidence) * impact` with ties resolved by
confidence then seeded rank. Under a count budget each verification costs one unit.
I2 compares joint group impact per verification against the highest single-item priority.
I3 and I4 include uncertainty directly. An I1 priority of zero can also arise from a reported
confidence of one, so a strict residual test checks the underlying sensitivity separately.

## Reproduce the offline checks

Set `PILOT` to a directory containing the original `data/` and `labels/` directories.
In PowerShell use the following commands.

```powershell
$PILOT = Join-Path $HOME 'Downloads\route_pilot_3\route_pilot'
python -m rdg --cache $PILOT --window 8192 --task pairs:11 --contract examples/replay.json
python -m scripts.check_rdg $PILOT --workers 3 --policies dynamic_stop dynamic_fb static_fb confidence random --out results_offline/check.json
python -m scripts.compare_rdg $PILOT --contract examples/replay.json --tasks pairs:1 pairs:11 pairs:19 count:HUM mode --out results_offline/comparison.jsonl
```

The regression checks the frozen fingerprint and dataset manifest. It compares the exact chosen
record sequence, spending and F1 at each of the ten pilot grid points and final role flags.
The December run matched all 500 cases at seed 0 across five windows, twenty pair queries and
five policies, with 551,328 picks. This is a compatibility check on previously examined data.

The comparison runner scores the final output after each run. It reports pair F1, count absolute
error or mode exact match. On the 8K example the three offline policies tied on the three
pair queries and the count. Only the static policy got the mode right. These are exploratory
checks on one window. Cached verifications measure effort in records. Execution times describe
the local replay and exclude the historical inference time.

## Optional live models

Only use a server authorized for the input data. The [chat adapter](../rdg/backends.py) accepts
a full OpenAI-compatible chat completions URL and optionally reads `RDG_API_KEY` from the environment.
It expects a JSON array of id and probability vector objects in input order from each labeling model,
and reported `usage.total_tokens`. Verification is an independent second classification. Supply
a JSON array of records with `text`, integer `key` and an ISO `when` date for pair queries.
Pass the model names served by your own deployment and its actual total sequence bound.

```sh
python -m rdg --input items.json --task pairs:11 --contract run.json \
  --endpoint "$CHAT_URL" --classifier "$BASE_MODEL" --verifier "$CHECK_MODEL" \
  --token-bound "$CONTEXT_LIMIT" --max-output 1024 --trace traces/live.json
```

To add a model planner use `--policy model --planner "$PLANNER_MODEL"` with the same endpoint.
To compare four generators on cached classification data, add `--planner`, `--endpoint` and
`--token-bound` to the comparison command. Only planning then uses live inference.
Use `--micros-per-token` to declare a uniform reference rate when limiting monetary cost.
Model proposals contain one or more batches such as `[[9, 4], [4], []]`. An empty batch
proposes a stop. Keep the pending-record view within the planner's context limit.

### Qwen3 on Clipper

For a server that accepts the vLLM chat template option, append `--disable-thinking` to the
existing run command. Keep the original input, contract, model names and output limit, and
choose a fresh trace filename. For example, with the same shell variables as above, run

```sh
python -m rdg --input items.json --task pairs:11 --contract run.json \
  --endpoint "$CHAT_URL" --classifier "$BASE_MODEL" --verifier "$CHECK_MODEL" \
  --token-bound "$CONTEXT_LIMIT" --max-output 1024 --disable-thinking \
  --trace traces/live-no-thinking.json
```

This sends `"chat_template_kwargs": {"enable_thinking": false}` at the top level of every
live classification, verification and planning request. The field is omitted by default.
`python -m scripts.compare_rdg` accepts the same flag for its optional live planner.
The run summary or comparison configuration records `disable_thinking` when enabled for live
inference. Cached observations, prompts, selection rules and scoring are unchanged.

### Diagnosing live failures

Look for the operation and model on stderr. With `--trace`, check `events[].receipt.error`
for a classification or verification failure and `events[].error` for a planner failure.

| Diagnostic | Meaning |
| --- | --- |
| `response_json_decode_error` | The HTTP body could not be decoded as JSON. |
| `response_schema_error` | The response lacks a usable choice, string content or positive integer token count. |
| `content_json_decode_error` | The message is empty or invalid JSON, including extra prose, reasoning tags or code fences. |
| `content_schema_error` | The JSON has the wrong shape, record order, probabilities or route format. |
| `truncated_response` | The HTTP read was incomplete or the server reported a length limit. Even parseable partial answers are rejected. |

An unfinished JSON string alone cannot establish truncation. Check the server's finish reason.
The adapter never extracts JSON from surrounding text, normalizes invalid probabilities or
retries a failed request. Every attempt counts once. A valid `usage.total_tokens` is charged
even after a cutoff or validation failure. If usage cannot be established, the full reservation
is charged. Existing failure and abstention rules still apply.

For a short diagnostic run, add `--log-raw-responses` to either command. This logs at most
512 escaped characters of each available `message.content` string to stderr, including
successful replies. It is off by default. The preview excludes headers and separate reasoning
fields and stays out of the JSON trace. Model text may repeat private inputs, so treat captured
stderr and Slurm logs as sensitive. The HTTP tests use mocked replies. An end-to-end Clipper
rerun is needed to confirm the fix on the deployed model.
