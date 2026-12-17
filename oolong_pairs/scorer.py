"""Exact unordered pair-set scoring."""
from __future__ import annotations
import re
from typing import Iterable

# The benchmark's required output format is "(user_id_1, user_id_2)". Parentheses are REQUIRED
# (corrected 25 November 2026): the earlier pattern made them optional, so dates such as
# "Jun 16, 2024" and comma-separated ID lists were read as pairs. See results/RESCORING_AUDIT.md.
_PAIR = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def parse_pairs(items: Iterable[str] | str) -> set[tuple[int, int]]:
    """Parse '(a, b)' pairs (a list, or one text blob) into canonical unordered pairs; parentheses required.
    Self-pairs are dropped; duplicates and order are ignored."""
    text = items if isinstance(items, str) else "\n".join(items)
    out = set()
    for a, b in _PAIR.findall(text):
        a, b = int(a), int(b)
        if a != b:
            out.add((a, b) if a < b else (b, a))
    return out


def format_pairs(pairs: set[tuple[int, int]]) -> list[str]:
    return [f"({a}, {b})" for a, b in sorted(pairs)]


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    """Precision, recall, F1. Convention: both empty => (1, 1, 1)."""
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
