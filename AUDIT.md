# Audit of the OOLONG-Pairs experiments

3 December 2026. Sources: the RLM paper v3 (arXiv:2512.24601v3), the λ-RLM paper (arXiv:2603.20105) and
public code, the `rlms` 0.1.3 package, the OOLONG-Pairs dataset card, and the saved traces of the 8K and
16K pilots. No paid calls were made and the frozen harness was not changed. Every figure from our runs
is from 4 queries on a single 16K context, each run once. Treat all of them as anecdotal.

## 1. Confirmed methodological problems

1. **Our λ-RLM baseline is not the paper's method.**
   - The paper runs OOLONG-Pairs as a *pairwise* task: SPLIT → MAP → PARSE → CROSS (its Table 3 and
     Algorithm 5).
   - The public code has no pairwise task type and no CROSS-based plan. Its menu is summarization, qa,
     translation, classification, extraction, analysis and general.
   - Gemini 4 Argon picked `extraction` or `analysis` in all 5 runs where the choice was logged, and the
     token counts show the earlier, unlogged run also left out the question. For those types the
     public code builds the answering prompt without the question.
   - Our integration is correct: λ-RLM extracted the question from our prompt exactly. The score of 0
     therefore measures the public code, not the published algorithm, and must not be reported as
     "λ-RLM" without that qualification.
2. **Our RLM is the current package, not the paper's configuration.**
   - **Prompt:** `rlms` 0.1.3 uses a short system prompt plus an "orchestrator" addendum and submits
     answers through an `answer` dictionary. The paper's prompt (Appendix C.1) is a different, longer
     text that uses `FINAL()` / `FINAL_VAR()` and strongly encourages sub-calls.
   - **Reasoning effort:** the paper ran GPT-5 at medium; ours was Gemini's default, never set.
   - **Per-call limit:** the paper states no time limits. The package's Gemini client has a 300 s
     per-call timeout, which caused the query-19 failure (`504 DEADLINE_EXCEEDED` on a 300 s root call).
   - **Run limit:** our own 20-minute limit caused the query-2 failure.
   - **Answer recovery:** on a timeout, the package returns the last model message, not the REPL
     state, so query 2 scored 0.
3. **The limits are not symmetric across systems.**
   - Our REST client (base model, CodeAct, ours) has a 900 s per-call timeout and retries transient
     errors. RLM and λ-RLM go through the `rlms` client: 300 s, no retries.
   - RLM's main calls took up to 300 s each. CodeAct's longest call took 203 s.
   - The 20-minute wall-clock limit is identical for all, but only RLM came near it.
4. **Our CodeAct differs from the paper's on several counts at once.**
   - **Interface:** native function-calling tools, not the paper's THINK/ACT text protocol with an
     `ANSWER:` line.
   - **Retrieval and sub-calls:** no BM25 retriever and no sub-calls.
   - **Setting:** a different model and context length.

   The closest published row is "CodeAct (+ BM25)", 24.7 at 32K. Since Appendix C.1 appears to remove
   the retriever for non-BrowseComp tasks, that row may effectively have run without one, but this is
   inferred, not stated.
5. **The traces are incomplete.**
   - The harness truncates what it saves: CodeAct tool arguments and outputs at 4,000 characters; RLM
     responses at 4,000, code at 3,000 and output at 2,000.
   - We cannot fully reconstruct how CodeAct labelled the 388 questions, which contradicts the goal of
     preserving complete traces.
6. **Costs mix two price regimes.**
   - Argon's price doubled on 1 December. Stored run costs use the price on the run date.
   - The report reprices anything it recomputes (Experiment B costs, the 8K CodeAct row) at today's
     price. Any run from now on is priced at double the pilot's rate.
   - Cost comparisons need one fixed reference price.
7. **The internal comparison does not test the framework.**
   - In the cached replay, R1 cannot act (the cached labels fix the batch size) and R3/R4 are free and
     deterministic.
   - The only difference from the confidence cascade is R2's ordering, plus one fewer verification at
     16K (38 against 39, from rounding the budget).
   - It is evidence about impact-aware verification, not about rule-based route generation.
8. **A deterministic baseline is missing.**
   - "Strong model labels everything, then the same deterministic aggregation" was never run live.
   - In the pilot, RLM, CodeAct and the cached strong-only pipeline produced *identical* answer sets on
     query 12; RLM and CodeAct were identical on query 7; ours (unlimited) equalled CodeAct on query 19.
   - Without that baseline, we cannot tell how much any system adds beyond a strong model labelling
     every record.

## 2. Plausible but unverified explanations

- **Why the base model and CodeAct beat their published numbers (0.730 and 0.950 here, against
  0.1 and 24.7 in the paper):**
  - **Answer size:** 16K answers average 751 pairs (at most 2,080); 32K answers average 3,229 (at
    most 10,440). At the roughly 15 output tokens per pair we observed, the largest 32K answers need
    about 150K output tokens, which most models cannot emit in one call.
  - **The model:** Gemini 4 Argon is newer than GPT-5.
  - **CodeAct's method here:** it pasted the records into Python and labelled them itself, which is
    close to a strong model labelling every record.

  None of these has been tested.
- **Contamination:** the records are TREC questions, a public dataset.
  - RLM's code asked a sub-model for the "official TREC ground-truth labels (`train_5500.label`)":
    6–25 mentions of TREC per run.
  - CodeAct's code also mentions TREC. Our classifier prompt does not.
  - Recalling memorised gold labels may lift any system above what semantic labelling allows. We
    cannot measure this.
- **A score ceiling set by annotation conventions:**
  - In 13 of the 388 records at 16K, both of our models agree on a label and the gold label differs.
  - Most follow TREC conventions rather than plain meaning: "What party was Winston Churchill a member
    of?" is HUM in gold; "What is HTML?" is ABBR.
  - This likely caps semantic labellers near 0.95 F1 and rewards recall of TREC labels.
- **Thinking:**
  - REST calls almost never reported thinking tokens (0 for the base model, λ-RLM and ours; 4,514
    once for CodeAct).
  - RLM's main calls through the SDK reported 13,000–39,000 per run.
  - Either Argon adapts its thinking to the prompt (RLM's orchestrator prompt asks for planning) or
    the two paths report it differently. The billing console can settle which.
- **The cached-input discount:** we price cached input at Google's published cached rate, assuming
  automatic caching is billed that way. This has not been checked against an invoice.
- **RLM's query-2 timeout:** the trace shows repeated re-checking of borderline labels. That may be
  driven by the package's orchestrator addendum ("verify… before flipping ready") rather than by the
  method itself.

## 3. Results that remain trustworthy

- **Gate 1:** all 160 official answer sets are reproduced under the corrected scorer, and the
  20-query interpreter is correct.
- **Query interpretation:** our system produced the correct specification in 10 of 10 live runs
  (8K and 16K).
- **The preregistered holdout result for impact-aware verification against confidence ordering**
  (AUC over 0–30% budgets): +0.029 and +0.015 on the two untouched contexts; 5 wins and 0 losses over
  the five contexts, mean +0.024.
  - It is descriptive only: the contexts share 55–92% of their question texts, so there are no
    p-values.
  - Priorities were checked against brute-force enumeration in tests.
  - Gold labels are kept out of every targeting policy: tests forbid those modules from importing
    gold-reading code.
- **The early stop is cheap but not exact:** on the cached labels it verifies about half the records
  and leaves 0.002 F1 unrecovered on average (at most 0.04).
- **Verification can hurt:** at 16K the strong model would fix 24 of the cheap model's errors and
  break 3 correct labels; at 32K it would fix 59 and break 9. The priority score ignores the strong
  model's own reliability.
- **Failure records and isolation:** every failure is recorded with its cause, every excluded run is
  kept, and the CodeAct sandbox passed its checks on your Windows computer.

## 4. Claims the current evidence cannot support

- That rule-based route generation outperforms LLM-based or other route generation. That comparison
  has never been run.
- That our system beats RLM or λ-RLM. The λ-RLM tested is not the published algorithm; RLM ran under
  limits that caused both its failures; and it is 4 queries, one run each.
- That our system is more accurate than CodeAct or a strong-only pipeline. On the pilot queries they
  are statistically indistinguishable, and often identical.
- Any statement about variability, or about 32K, where the paper's results sit.
- That the cost advantage carries over unchanged. It is attributed partly to a cached pass, and it
  rests on unverified cache and thinking accounting.
- Any claim about R1, R3 or R4. They have no ablation that could show value.

What the evidence does support: at 16K, a cheap-classify, impact-aware verify, deterministic-aggregate
pipeline with unlimited verification matched the strongest baselines in this pilot at about a quarter of
their attributed cost (the 10% setting cost about a tenth, at lower quality). It is unknown whether that comes from route generation or from
task-specific engineering.

## 5. Recommended corrections, ranked

1. **Add the missing baseline:** a live strong-only deterministic pipeline (our aggregation and the
   same interpreted query specification) to every comparison.
2. **Relabel and qualify the baselines:** "λ-RLM (public code)" and "CodeAct-style, Gemini tools";
   report RLM as `rlms` 0.1.3 with its prompt and limits stated.
3. **Fix observability:** save untruncated tool arguments, code and outputs. This is a harness change,
   so it needs a new frozen version and a protocol note.
4. **Fix the price regime:** report every cost at one stated reference price (e.g. the November list
   price), alongside the price actually paid.
5. **Obtain the official scorer:** `run_all.py` is not in the dataset repository. Ask the RLM authors,
   or check their GitHub repository, then confirm our pair-set F1 matches it.
6. **Add sensitivity runs, separately labelled:**
   - RLM with relaxed limits, using the package's own `timeout` setting (900 s) and no wall-clock
     limit, under a spending limit instead;
   - RLM with the paper's Appendix C.1 prompt, if the verbatim text can be obtained;
   - λ-RLM forced to question answering;
   - a reimplementation of λ-RLM's published pairwise algorithm.

   The last one is essentially classify-then-aggregate, which also marks how close our pipeline is to
   λ-RLM's published design.
7. **Measure variance:** repeat the stochastic systems before claiming any ranking.

## 6. Proposed experiments and estimated cost

All prices are December list prices: Argon $4 / $20 per million input / output tokens, cached input
$0.20; Flash-Lite unchanged. Each estimate scales the measured 16K pilot cost per query. The
uncertainty is about ±50%.

| # | Experiment | Resolves | Estimated cost |
|---|---|---|---|
| E1 | Live strong-only pipeline at 16K: Argon labels all 388 records once, deterministic answers for all 20 queries; repeated 3 times | §1.8; label variance | ~$1 |
| E2 | Controlled route-generation test at 16K, 20 queries: rule-based generator against an LLM controller (Argon) choosing among the *same* four route templates under the same budget; cached cheap labels, live verification; 2 runs each | the central research question | ~$8–15 |
| E3 | RLM sensitivity on queries 2, 7, 12 and 19: relaxed limits; optionally the paper's prompt | whether limits or prompt caused RLM's failures | ~$6–10 |
| E4 | λ-RLM sensitivity on queries 2, 7, 12 and 19: forced QA; our pairwise reimplementation | the λ-RLM confound | ~$2–3 |
| E5 | Finish 16K: the other 16 queries for ours (both settings), E1's pipeline, the base model, RLM and CodeAct, one run each | per-query coverage | ~$40 |
| E6 | 32K on 6 stratified queries: pipelines and verification (cached labels exist), plus RLM and CodeAct, one run | the paper's setting | ~$25–35 |
| E7 | Repeats: 2 extra runs of RLM and CodeAct on 6 queries at 16K | variability | ~$25 |

**Recommended first step:** E1, E2, E3 and E4 together, about $17–29. These settle the open questions
(whether the pipeline adds anything beyond strong-only labelling, whether rule-based beats LLM route
generation on identical primitives, and whether RLM and λ-RLM were disadvantaged) before spending on
E5–E7.

E2 needs a new system, and E3/E4 need sensitivity variants. These are harness additions, so they
require a new frozen version and a preregistered protocol before any paid run.
