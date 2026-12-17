# End-to-end comparison on OOLONG-Pairs (Experiment A) and internal analysis (Experiment B)

Protocol fixed on 23 November 2026, before any live run of the baselines.

## Questions

- **A. Is the engineered system competitive?** Our complete system against general-purpose
  long-context methods, each run as its authors intend, same models, same inputs, same scorer.
- **B. What does the route generator add inside it?** Our system with and without adaptive route
  generation, from the cached predictions (`scripts/report.py`, second table).

## Systems

| Name | What it is | Models |
|---|---|---|
| `ours_10` | InterpretQuery + rule-based route generator, verification budget 10% of records | cheap classifies, strong interprets and verifies |
| `ours_full` | same, unlimited verification budget (stops when no record can change the answer) | same |
| `direct` | base model: whole context + question in one prompt, no system prompt (RLM paper's base-model baseline) | strong |
| `lambda_rlm` | official λ-RLM code (`third_party/lambda_rlm.py`, unmodified), the repository's prompt format | strong |
| `rlm` | official RLM (`rlms==0.1.3`), local REPL, depth 1, 30 iterations; root strong, sub-calls cheap (mirrors the paper's GPT-5 root / GPT-5-mini sub-calls) | both |
| `codeact` | CodeAct-style agent following the RLM paper's description: context in the prompt, persistent Python tool, no sub-LM calls, no BM25. **Our implementation**; the paper's prompt is not published | strong |

Strong = `gemini-4-argon`, cheap = `gemini-3.5-flash-lite`. Every system gets exactly the unlabeled
context text and the official question text. Answers are parsed and scored by the same exact pair-F1
scorer against the official gold files.

## What "ours" is charged for

- **InterpretQuery:** a strong-model call that turns the question text into our declarative
  specification. No hand-written specification is used at run time. Its tokens are charged.
- **Classification:** taken from the cached real cheap-model pass (same model, same prompt), not
  re-run per query. Each query is charged the full logged tokens of that pass, and its latency is the
  logged per-batch latencies summed sequentially. This overstates our latency, since batches could run
  in parallel.
- **Verification:** live strong-model calls, 5 records per call.
- **Aggregation and pair construction:** deterministic code, free.

## Cost accounting

All costs come from the tokens each API call reports, including thinking tokens, priced with the
standard paid-tier prices read on 23 November 2026:

- `gemini-4-argon`: $2 / $10 per million input / output tokens. **These double on 1 December 2026.**
- `gemini-3.5-flash-lite`: $0.30 / $2.50.

The official `rlms` Gemini client does not count thinking tokens. The harness adds them; this does
not change RLM's behaviour.

## Primary outcomes

Mean pair-F1 per query and mean USD per query at context 32,768 (the RLM paper's main OOLONG-Pairs
setting), over the 20 official queries. Also reported:

- the 8,192 and 16,384 contexts;
- precision, recall, median latency;
- runs that failed or hit a limit, kept in every mean with the score of whatever they returned;
- InterpretQuery accuracy against the hand-written specifications.

Everything is descriptive: one run per system per query, and the contexts share question texts. The
holdout contexts (65,536 and 131,072) are not used here until the preregistered holdout replay is done.

## Known limitations

- One run per (system, query); run-to-run variance is not measured.
- `codeact` is our implementation of a published description, not the authors' code.
- `rlm` and `codeact` execute model-written Python on the machine running the harness. The REPL
  namespace is restricted (no eval or exec) but it is not a sandbox. `--rlm-env docker` isolates RLM
  if Docker is available.
- The official `rlms` Gemini client has no retry on rate limits. A rate-limit error inside an RLM
  sub-call is returned to the model as an error string, as the library is designed.
- Our system is specialised to this task family: the predicate schema, aggregation and pair
  construction are engineered; only the per-query specification is produced at run time.

## Running

```
python -m venv .venv-compare
.venv-compare\Scripts\activate
pip install -r requirements-compare.txt
$env:GEMINI_API_KEY = "..."
python scripts/compare.py --pilot                          # 6 runs, about $1-3
python scripts/compare.py --lens 32768 --max-usd 100       # main setting, about $50-100
python scripts/compare.py --lens 8192 16384 --max-usd 150  # the rest
python scripts/report.py                                   # writes results/REPORT.md
```

The run is resumable: rerunning a command skips finished runs. Answers and traces are saved under
`results/`.

## Instrumentation and audit (added 25 November 2026, before any 16K run)

Observation only; no system's algorithm, prompts, task selection or execution strategy changed.

- **Every API call is recorded** in the run's trace file (`results/traces/`): prompt size, whether the
  run's question appears in the prompt, finish reason, block reason, API-reported token counts
  (including thinking and cached tokens), latency, and any exception. For RLM and λ-RLM this is done
  by wrapping the official `rlms` Gemini client's methods; return values and exceptions pass through
  unchanged.
- **λ-RLM:** the selected task type, the raw task-detection reply, the computed plan, the question
  λ-RLM extracted from the prompt, the full prompts' sizes and the full responses. A diagnosis then
  separates: API failure, integration or execution error, the question not extracted from the prompt
  (integration), a task type whose answering prompt omits the question (method behaviour), empty model
  responses, and an answer without pairs. The vendored file is checked against its recorded SHA-256
  before every run.
- **λ-RLM invocation check:** the harness calls λ-RLM exactly as the repository's
  `benchmarks/benchmark.py` does: the prompt `Context:\n{context}\n\nQuestion: {question}\n\nAnswer:`,
  `LambdaRLM(backend, backend_kwargs, context_window_chars=100_000, verbose=False).completion(prompt)`,
  and no `query` argument. Differences: the Gemini backend instead of NVIDIA NIM, and no sampling
  arguments. The repository's benchmark passes temperature 0.6, top-p 0.7 and max_tokens 4096 for its
  OpenAI-compatible backend, but the `rlms` Gemini client does not forward sampling arguments, so
  they would have no effect. The public repository has no OOLONG-Pairs loader (its "oolong" set is
  LongBench-v2 QA), so how the paper ran OOLONG-Pairs cannot be checked.
- **Empty replies** are retried twice; a persistent one is classified as an API failure, the
  output-token limit (`MAX_TOKENS`), a content filter, thinking returned without text, no candidate,
  or unidentified.
- **Audit log:** `results/audit.jsonl` is append-only and records every run ever executed, with a run
  id and a hash of the harness code. Runs excluded for a confirmed harness defect are copied there
  with the reason and stay out of every mean. A rerun of such an instance is marked
  `rerun_of_excluded_run`, and both appear in the report.
- **Diagnostic reruns** of runs with no defect (λ-RLM's pilot) go to a separate folder
  (`results_diag/`) and do not replace or join the comparison.

## Corrections before the 16K run (25 November 2026)

Both were made because of confirmed defects found in the 8K pilot, not because of any score.

1. **Pair scorer.** Answers are scored on pairs written in the benchmark's required format
   `(id1, id2)`; the parentheses are now required. The old pattern made them optional, so dates such
   as "Jun 16, 2024" and comma-separated lists of user IDs were read as pairs. The correction applies
   to every system and to the gold files. `scripts/rescore_audit.py` rescored every saved answer under
   both rules and wrote `results/RESCORING_AUDIT.md`.
2. **CodeAct interface.** With the text-block protocol (code in ```python blocks, `final_answer()`),
   Gemini 4 Argon ended every turn with the API stop reason `MALFORMED_FUNCTION_CALL` and returned no
   text: 3 of 3 attempts on 25 November, and consistent with the excluded run of 24 November. The
   system is now **"CodeAct-style agent adapted to Gemini"** (`codeact_gemini`):
   - the same two actions are offered as native function-calling tools, `run_python(code)` and
     `submit_answer(answer)`;
   - the system prompt differs only in the two sentences that name these tools;
   - the task input, model, 20-turn limit, time limit, spending limit and output truncation are
     unchanged, and it is still our implementation, not the authors' code;
   - the model's turns are returned to the API unchanged (they can carry thought signatures).

   Model code now runs in an isolated process (`oolong_pairs/sandbox.py`):
   - the base Python interpreter, started with `-I -B`, in a fresh empty folder;
   - no credentials in its environment;
   - an audit-hook policy that refuses network sockets, process creation, ctypes, and any file access
     outside that folder (read-only access to the Python installation is allowed so imports work);
   - a 120 s limit per execution, after which the process is restarted and the agent is told its
     variables were lost.

   This is a Python-level sandbox, not an operating-system one. The text-block variant (`codeact`)
   is retired: its runs stay in `audit.jsonl` and are listed in the report, not averaged.
3. **Freeze.** After the corrected CodeAct pilot, `scripts/freeze_harness.py` records the harness
   fingerprint in `HARNESS_FROZEN.json`. `compare.py` then refuses to run a changed harness.
   Prompts, generation settings and evaluation settings are not changed in response to scores.
4. **Cost accounting (cached input).** The CodeAct pilot's trace showed Gemini's automatic context
   cache serving 7,339–20,433 input tokens per turn (`cachedContentTokenCount`). These tokens are
   billed at the cached rate ($0.10 per million for Argon, $0.03 for Flash-Lite) rather than the input
   rate, but had been charged at the full input price. Costs are now cache-aware for every system.
   Runs recorded earlier are recomputed in the report from their per-call trace when it is complete;
   otherwise their figure is marked as an upper bound. Prices follow the published schedule, so Argon
   is priced at $4 / $20 from 1 December 2026. `--per-run-usd` is checked before each turn, so a run
   can exceed it by the cost of its last turn.
