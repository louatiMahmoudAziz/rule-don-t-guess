# Offline comparison of E1 through E7

[E6 and E7](E6-E7.md) use IDs 1, 4, 8, 10, 11 and 20. The reporter chooses the
reference by benchmark length. E6 contributes one 32K row per condition. E7
contributes two 16K rows per agent. Supply the original full E5 relaxed RLM
and CodeAct directories alongside the matching E7 directories to include seed
101. Only the six selected E5 answers enter the variability calculation.
The original 20-query rows and their charges stay intact.

With E7 inputs, `variability.csv` and `comparison.json` include all seed scores,
means, sample standard deviations and failure and fallback counts per question
and across six-query means. Missing E5 evidence produces a provisional two-seed
summary. Incompatible or ambiguous baselines cannot be pooled.
For CodeAct, E5 and E7 must also use the same request timeout to pool seed
101 with seeds 202 and 303. A timeout mismatch produces a two-seed provisional
summary with its reason. Single-query diagnostics never enter E7 variability.
`panel_f1` and `audit_four_f1` are blank when the corresponding set is incomplete.
`context_length` identifies the benchmark. `deployment=codeact-40960` identifies
the larger server window for E6 CodeAct. A row's cost covers its entire query
set even when a subset score is displayed.

For Direct and CodeAct, `queries.csv` shows the request deadline and failure
category, and `systems.csv` counts timeout, inference, reasoning and limit
failures. Historical journals are interpreted using recorded HTTP status and
error information. The diagnostic rows are identified by `run_kind=diagnostic`.
Selective Direct retry rows use `run_kind=direct-retry` with original,
fresh and final selected usage retained in `comparison.json`. Combined row
usage includes every original and fresh attempt, including the failed calls
that were superseded for scoring. If the original run is also provided, its
costs overlap with the retry row. Use `new_usage` to determine additional
inference work.

An [E2 directory](E2.md) supplies four rows, one per generator and repetition.
Each row includes one cache and the common interpretations. E2's own
`summary.json` reports paired differences and charges shared work once across
arms. Its `by_stage.plan` entry isolates the LLM planning calls.

Pass complete run directories in the desired row order. Supply the original data
to verify every stored answer against the pinned references. For a CPU job on
Clipper, replace the example directories with actual completed run paths.

~~~bash
runs=(../experiments/e1-32b ../experiments/e3-relaxed-12345 \
      ../experiments/e4-public-12346 ../experiments/e4-forced-qa-12347 \
      ../experiments/e4-pairwise-12348 ../experiments/e5-direct-12349 \
      ../experiments/e5-codeact-12350 ../experiments/e5-rlm-12351 \
      ../experiments/e5-ours-10-12352 ../experiments/e5-ours-full-12353)
sbatch slurm/report.slurm "${runs[@]}"
~~~

Alternatively, use Python 3.11+ offline. The reporter uses only the standard library
and the checkout. No model, job, API key or GPU is required.

~~~bash
python -m reporting --out ../experiments/comparison-01 --data data "${runs[@]}"
~~~

The Slurm wrapper always supplies `--data` and defaults to `../experiments/report-JOBID`.
Without `--data` the Python command uses saved scores and records `rescored=false`.
Use `--e1-model Qwen3-32B` only for a verified opaque E1 alias. Conflicting model
identities fail validation. Keep the output outside every source directory. Existing
destinations are refused. No input is written or updated.

## Reading the output

- `report.md` is an overview. Compare four-query runs only on the audit subset
  (2, 7, 12, 19). Full-set means cover all 20 questions. Each mean weights every
  question equally. Failed and limited queries stay in the denominator. Inspect
  fallback and failure counts alongside F1. The reporter does not rank systems.
- `systems.csv` has one row per run or E1 repetition, with coverage, precision,
  recall, F1, attempts, latency, token counts, known costs and missing usage.
  Times represent summed query durations plus shared work once. E1 separates
  classification and scoring in JSON. These are measured component times and
  exclude server startup and Slurm queue time.
- `queries.csv` lists per-question scores and marginal inference work. The
  `standalone_cost` column includes a shared classification pass if the question
  used it. For E1 every answer shares the same pass, so marginal inference is
  zero. For E5 verification, standalone charges reproduce the pilot convention.
  Do not sum standalone costs to estimate actual inference.
- `comparison.json` retains query details, source paths, protocol fingerprints,
  distinct E1 seeds and repetitions, status, fallback, per-model and per-role
  accounts, known subtotals and sensitivity to 4B output coefficients 36 and 60.
  Inspect `usage` for full coverage and `new_usage` for fresh E5–E7 inference.
  Carried trajectories count once in a full row. A cache counts once within
  each condition. Rows may share evidence, so their sum is not a job ledger.

[Pricing](PRICING.md) is fixed at `siliconflow-inspired-v1`. Input/output weights
are 36/26, 60/60 and 140/570 for Qwen3-4B, 8B and 32B respectively. These abstract
reference units do not measure actual spending, energy or FLOPs. Missing counters
yield null totals, blank CSV fields and a dash in Markdown. The known subtotal
still includes any reported component. Count every attempted call including
failed responses and retries. Cached input gets the full input rate.

E1 prices come from original batch counters via the offline repricer. E3–E7
charges are replayed from journals and checked against summaries. Validation
rejects mismatched inputs, altered E4–E7 traces, duplicate query IDs, incomplete
coverage and unfinished requests. Use `python -m e3.audit RUN` to investigate
an interrupted E3 run separately. Raw pilot Gemini runs, E0 calibration records
and standalone cheap caches are outside this comparison. Report the supplied
predicate in E1 and E4 pairwise and the native-tool CodeAct adaptation explicitly.
