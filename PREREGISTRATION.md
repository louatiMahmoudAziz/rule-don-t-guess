# Preregistration - replay pilot for impact-aware verification (R2)

Registered 12 November 2026, before any official data or live model output was seen.
Scope: a feasibility test of one rule. It is not a test of the route generator as a whole.

## Primary outcome
Paired difference in normalised pair-F1 AUC over verification budgets 0-30% of records:
**impact_fb - confidence** (the confidence-only cascade).
- AUC: trapezoidal area under exact pair-set F1 vs budget fraction on [0, 0.30], divided by 0.30.
- Per context: mean over the 20 official queries. Unit of analysis: the context.
- Budget grid: 0, 1, 2, 5, 10, 15, 20, 30, 50, 100% of records.

## Policies
- Main: `impact_fb` - priority (1 - c_r) * w_r, then confidence order once all priorities are zero.
- Baseline: `confidence` - lowest cheap-model confidence first.
- Secondary / ablations: `impact` (heuristic early stop), `impact_only` (w_r alone), `random` (mean of 10 seeds).
- Verification replaces the cheap label with the independently obtained strong label.
- Cheap and strong model: two Google Gemini models through Google AI Studio (ids: cheap `gemini-3.5-flash-lite`, strong `gemini-4-argon`);
  same provider, prompt, schema, batch size (25). (Amended 13 November 2026 from `gpt-5.4-mini` / `gpt-5.4`
  because of an OpenAI billing problem; changed before any model output was seen.)
- Classification failures (no schema-valid reply after retries) are an explicit `FAIL` state, never a
  substitute category. Cheap `FAIL`: the record counts in no category, has confidence 0, and stays
  verifiable. Strong `FAIL`: verifying the record consumes budget and leaves the label unchanged.
  Failures count as errors in accuracy diagnostics and are also reported as separate counts.
  (Amended 12 November 2026, before any official data or model output was seen.)

## Reported separately from the primary outcome
Full-range AUC (0-100%); mean F1 at every budget; verifications actually executed per budget;
unrecovered F1 after the `impact` early stop; cheap and strong accuracy, error overlap, and AUROC of
confidence for cheap errors; logged token usage (an estimate basis, not invoiced cost).
Budgets are verification counts, not API cost. Secondary contrasts are descriptive, with no
multiplicity correction.

## Inference rule
Context-level confidence intervals and p-values are computed only if `scripts/check_overlap.py`
supports treating contexts as independent. Otherwise only per-context differences, their mean and
win/loss counts are reported, and no significance claim is made.

## To be fixed before the full classification passes (fill in, then freeze)
- Date semantics reported by Gate 1: strict dates, vacuous satisfaction allowed (160/160 official answer sets reproduced, 13 November 2026)
- Context lengths included (recorded 13 November 2026): the primary outcome uses the five official contexts of
  8192, 16384, 32768, 65536 and 131072 tokens. The contexts of 1024, 2048 and 4096 tokens (14, 39 and 89 records)
  are reported separately and do not enter the primary outcome.
- DEVIATION: this set was fixed only after two interim replays had been run and read (8192 alone; then 8192,
  16384 and 32768). Those three contexts are therefore EXPLORATORY. The 65536 and 131072 contexts had not been
  classified or replayed when this line was written; they are the only untouched data and are designated the
  CONFIRMATORY HOLDOUT. Code, prompt, models, batch size, policies, budget grid and metric are frozen as of this
  entry. The holdout replay is to be run once. Report the five-context primary outcome together with the
  three-exploratory / two-holdout split.
- Interim values seen before this entry (impact_fb - confidence, AUC 0-30%): 8192 +0.001, 16384 +0.040, 32768 +0.034.
- API-reported model versions (smoke tests, 13 November 2026): cheap `gemini-3.5-flash-lite`, strong `gemini-4-argon` (the API reports no dated snapshot)
- Reasoning-effort setting: none set; both models run at their provider defaults
- Outcome of the overlap analysis: no shared records or users, not nested, but 55-92% of question texts in shorter
  contexts reappear in the longest ones. Contexts are not fully independent; inference stays DISABLED (descriptive only).

## Not claimed
Measured API cost or latency of targeted verification; any guarantee from the early-stop rule;
any conclusion about adaptive batching, aggregation, pair construction, or route generation.

## Results (recorded 24 November 2026)
- CONFIRMATORY HOLDOUT (65536, 131072; run once, `replay_holdout.json`): impact_fb - confidence, AUC 0-30% =
  +0.029 and +0.015 (mean +0.022, 2 wins / 0 losses). Cheap accuracy 0.910 / 0.944, strong 0.962 / 0.970,
  confidence AUROC for cheap errors 0.77 / 0.77.
- PRIMARY, five contexts (`replay_primary.json`): mean +0.024, 5 wins / 0 losses
  (8192 +0.001, 16384 +0.040, 32768 +0.034, 65536 +0.029, 131072 +0.015).
- Secondary: impact_only - confidence +0.011 (4/1); random - confidence -0.020 (0/5). The impact early stop
  verified 49% of records on average and left 0.002 mean F1 unrecovered (max 0.040).
- No p-values or intervals: contexts share question texts (see the overlap analysis), as preregistered.

