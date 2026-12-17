"""Paired inference with the CONTEXT as the independent unit."""
from __future__ import annotations
import itertools
import random
from statistics import mean


def paired_summary(diffs: list[float], n_boot: int = 10000, seed: int = 0) -> dict:
    """diffs: one paired difference per independent context (treatment - baseline)."""
    n = len(diffs)
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(diffs, k=n)) for _ in range(n_boot)) if n > 1 else [diffs[0]] * 2
    obs = abs(mean(diffs))
    if n <= 16:                               # exact sign-flip permutation test
        cnt = tot = 0
        for signs in itertools.product((1, -1), repeat=n):
            tot += 1
            cnt += abs(mean(s * d for s, d in zip(signs, diffs))) >= obs - 1e-12
        p = cnt / tot
    else:
        cnt = sum(abs(mean(rng.choice((1, -1)) * d for d in diffs)) >= obs - 1e-12 for _ in range(n_boot))
        p = (cnt + 1) / (n_boot + 1)
    return {
        "n_contexts": n, "mean_diff": mean(diffs),
        "ci95": (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]),
        "p_signflip": p, "min_attainable_p": 2 / 2 ** n,
        "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs),
    }
