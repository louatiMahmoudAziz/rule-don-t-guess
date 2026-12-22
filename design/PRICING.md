# Frozen reference pricing · siliconflow-inspired-v1

The [reference table](../inference_cost.py) uses a snapshot of the
[SiliconFlow serverless catalog](https://www.siliconflow.com/models/serverless)
recorded by the project on December 22, 2026. No run needs a price lookup.
One integer cost unit represents **10⁻⁹ reference USD**. For each attempt, multiply
the full prompt count by the input weight and the completion count by the output
weight, then sum across all roles, models, failures and retries. Cached prompt
tokens are already included. Completion details such as reasoning counts are
subsets. No component is added twice. Actual bills, GPU time, FLOPs and energy
are separate quantities.

| Qwen3 | Input USD/M | Output USD/M | Input units/token | Output units/token | Basis |
| --- | ---: | ---: | ---: | ---: | --- |
| 4B | 0.03605327315163058 | 0.025966495419218746 | 36 | 26 | Extrapolation |
| 8B | 0.06 | 0.06 | 60 | 60 | Observed |
| 14B | 0.07 | 0.28 | — | — | Regression observation only |
| 32B | 0.14 | 0.57 | 140 | 570 | Observed |

## Derivation for 4B

For each price column independently, fit ordinary least squares to
`ln(P) = ln(a) + b × ln(N)` using only the three observed rows, with size `N`
in billions of parameters and `P` in USD per million tokens. Exponentiate the
intercept and evaluate `P(4) = a × 4^b`.

| Price | a | b | R² in log space |
| --- | ---: | ---: | ---: |
| Input | 0.015087470818842577 | 0.6283896310352942 | 0.9429369950697428 |
| Output | 0.0029613544198888587 | 1.5661611214879814 | 0.9008114138735718 |

Multiplying each tariff by 1,000 and rounding gives integer weights. The 8B and
32B rows retain their observed tariffs. The fit is an exploratory estimate using
three observations and one residual degree of freedom. It cannot establish the
provider's actual pricing formula. The extrapolated **4B output rate is lower
than its input rate**. This can favor strategies that generate many recursive
tokens. E3 reports the frozen value 26 alongside two sensitivity scenarios
using 36 (input parity) and 60 (8B output parity), holding all other weights
and the recorded trajectory fixed. Report any change in ranking. These
counterfactual totals cannot predict how different budget enforcement might
have changed the trajectory.

## Repricing existing E1 results

Historical E1 files keep their own rates, including the former 8B (1, 5) and
32B (4, 20) scheme. Leave those directories intact. Use an independent
destination for the common reference comparison.

```bash
cd /mnt/projects/mansours_project/rule_dont_guess/code
../.venv/bin/python -m e0 reprice --frozen-pricing \
  --e1 ../experiments/e1-16k \
  --out ../experiments/e1-16k-siliconflow-v1.json
```

The tool requires all 48 batch checkpoints. For opaque aliases, specify the
actual classifier with `--model`. The tool reads every attempt's raw usage,
including failed calls, and refuses conflicting identities or an existing
destination. Missing counts leave the corresponding total null, with a
known subtotal and missing-attempt count. Use a new directory for future
E1 inference because the accounting source hash has changed. The `--report`
option instead uses a separately reviewed [E0](E0.md) proposal. Neither path
edits checkpoints, summaries, traces or the reference table.
