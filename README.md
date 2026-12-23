# Rule, Don't Guess

The new [controller](rdg/) builds a computation graph over uncertain labels, proposes verification
routes, checks them against a resource contract and updates the answer after every batch.
Start with the offline demo on Python 3.11 or newer. It needs no packages, network or credentials.

```sh
python -m rdg
python -m pytest -q tests/test_rdg_graph.py tests/test_rdg_engine.py
```

The demo uses six synthetic records. Two corrections together make users 1 and 2 eligible.
The [implementation guide](design/IMPLEMENTATION.md) explains the example, the contract, cached
regression checks and optional model interface. See the [December proposal](design/ARCHITECTURE_v0.md)
for the original research questions.

## E2 paired route generation

[E2 on Clipper](design/E2.md) compares the rule generator and a Qwen3-32B
planner on the same four operations, cache, verifier and budget. The two
paired repetitions cover all 20 questions and account for every planning call.

## E6 and E7 on Clipper

[E6 and E7](design/E6-E7.md) use the same six queries selected by predicate
structure. E6 compares six conditions on 787 records at 32K. E7 collects two
additional 16K repetitions of relaxed RLM and CodeAct. [Reporting](design/REPORTING.md)
combines them with the corresponding E5 trajectories for three-seed variability.
Only E6 CodeAct uses a 40,960-token server window.

## E4, E5 and offline comparisons

[E4](design/E4.md) separates public λ-RLM, forced QA and an Algorithm 5 adaptation.
[E5](design/E5.md) covers all 20 queries with direct inference, native-tool CodeAct,
RLM and both historical verification budgets. [Reporting](design/REPORTING.md)
compares these runs with existing E1 and E3 evidence without editing any source run.

## E3 recursive baseline and frozen pricing

[E3 on Clipper](design/E3.md) compares the pilot and relaxed RLM limits on the four
audit questions. [Frozen pricing](design/PRICING.md) explains the 4B extrapolation
and how to reprice existing E1 traces into a new file. The independent
[E0 timing study](design/E0.md) produces separate proposals.

## E1 strong-only baseline

[E1 on Clipper](design/E1.md) runs three independent classification passes over the original
388 records and scores all 20 OOLONG-Pairs queries per pass. Use `python -m e1 --check --data data`
to validate the two 16K input files offline. Submit `sbatch slurm/e1.slurm` from the checkout
root to run vLLM and E1 together on a GPU. E1 has its own checkpoints and leaves the frozen
pilot and controller unchanged.

## Historical OOLONG-Pairs pilot

The following instructions describe the original pilot at the time of its creation. Some of its
commands use paid services. The new offline path above runs independently of those services.

Status: code complete and unit-tested on synthetic fixtures. **Not yet run on the official
benchmark** (the build sandbox could not reach huggingface.co) and **no real model calls made**.

## Run order (minimal pilot)
```
pip install huggingface_hub datasets pytest openai
python -m pytest -q                                            # 26 tests
python scripts/fetch_data.py --out data --max-len 131072       # 1. pin official files + checksums
python scripts/gate1_verify.py --data data --show-questions    # 2. Gate 1: must pass before anything else
python scripts/check_overlap.py --data data                    # 3. are context lengths independent?
python scripts/classify.py --data data --model gpt-5.4-mini --tag cheap  --smoke 20    # 4. API smoke tests
python scripts/classify.py --data data --model gpt-5.4      --tag strong --smoke 20
python scripts/classify.py --data data --model gpt-5.4-mini --tag cheap  --lens <lens> # 5. full passes
python scripts/classify.py --data data --model gpt-5.4      --tag strong --lens <lens>
python scripts/run_replay.py --data data --labels labels       # 6. the replay pilot
```
Pass the `--strict-dates/--vacuous-ok` values that Gate 1 reports to `run_replay.py`.
`classify.py` has not been run against a live API; step 4 is its first real test.

## What must be checked on real data (all unverified assumptions)
1. Line format `Date: ... || User: ... || Instance: ... [|| Label: ...]` (parser fails loudly otherwise).
2. The 20 query specs in `oolong_pairs/queries.py` were transcribed from a secondary copy of the RLM
   appendix. Gate 1 prints the official questions beside the specs and checks the gold answers.
3. Date semantics (strict vs inclusive, vacuous "all instances") - Gate 1 tries all four variants.
4. The split holding the OOLONG-Pairs contexts (`validation` per the dataset card).

## Layout
- `oolong_pairs/records.py` parser, gold isolation · `queries.py` 20 specs + interpreter · `scorer.py` exact pair P/R/F1
- `state.py` eligibility, enumeration-free pair counts, sensitivity w_r · `replay.py` policies (no gold access)
- `oracle.py` gold-reading code only: scoring eligibility, simulated classifiers · `stats.py` context-level paired tests
- `tests/reference.py` brute-force reference. It shares the spec transcription, so it catches interpreter
  bugs, not transcription errors; only Gate 1 on official answers catches those.

## Replay definitions and reporting rules
- Verification of a record replaces the cheap label by the cached strong label.
- Budgets are **verification counts** (fraction of records re-labelled), identical across policies.
  They are not API cost. Token usage of the two full passes is logged and reported as an estimate
  basis; nothing in the replay is invoiced cost or measured targeted-call latency.
- Two summaries are reported and must not be confused: `grid_mean` (unweighted mean F1 over the grid
  points, which over-weights small budgets) and `auc_0_30` / `auc_0_100` (normalised trapezoidal area
  under F1 vs budget fraction). The preregistered primary outcome is `auc_0_30`,
  impact_fb - confidence (see PREREGISTRATION.md); `grid_mean` is kept in the JSON only.
- `impact` stops when no pending record has non-zero single-record sensitivity. This is a heuristic,
  not a completeness proof: joint corrections can change exact-count answers while every w_r is 0
  (see `test_zero_single_record_impact_is_not_a_completeness_proof`). The runner reports how much F1
  the stop leaves unrecovered. `impact_fb` continues in confidence order.
- A record with no schema-valid reply is `FAIL`: no category, confidence 0 (cheap); a failed strong
  label leaves the current label unchanged when verified. `FAIL` is never scored as correct.
- Gate 1 fails unless at least one official context is present, every expected length has both files,
  each has question ids 1-20, and every gold answer set is reproduced. The synthetic fixture can only
  produce "SYNTHETIC SMOKE TEST PASSED" (with `--allow-synthetic`), never a Gate 1 pass.
- Inference is paired across contexts and assumes contexts are independent. Run `check_overlap.py`
  first. Intervals and p-values are withheld unless `--independence-supported` is passed.
- `classify.py` retries transient API errors (rate limit, timeout, 5xx) with exponential backoff
  (`--api-retries`, default 6). If they persist it stops without writing the failed batch; rerun to resume.
