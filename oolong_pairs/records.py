"""Parse OOLONG trec_coarse context windows into records.

ASSUMED line format (to be confirmed on the official data by scripts/gate1_verify.py):
    Date: Jan 06, 2023 || User: 12345 || Instance: <question text>
and, in `context_window_text_with_labels` only, a trailing `|| Label: <label>`.
The parser fails loudly if it cannot parse nearly all candidate lines.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

LABELS = ("DESC", "ENTY", "HUM", "NUM", "LOC", "ABBR")
FAIL = "FAIL"   # explicit classification-failure state: the record belongs to NO category
LABEL_NAMES = {
    "DESC": "description and abstract concept",
    "ENTY": "entity",
    "HUM": "human being",
    "NUM": "numeric value",
    "LOC": "location",
    "ABBR": "abbreviation",
}
_ALIASES = {
    "description and abstract concept": "DESC", "description": "DESC", "desc": "DESC",
    "entity": "ENTY", "enty": "ENTY", "entities": "ENTY",
    "human being": "HUM", "human": "HUM", "hum": "HUM", "human beings": "HUM",
    "numeric value": "NUM", "numeric": "NUM", "num": "NUM", "number": "NUM",
    "location": "LOC", "loc": "LOC",
    "abbreviation": "ABBR", "abbr": "ABBR",
}


def normalize_label(s: str) -> str:
    key = re.sub(r"[^a-z ]", " ", s.lower()).strip()
    key = re.sub(r"\s+", " ", key)
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(f"Unknown label: {s!r}")


@dataclass(frozen=True)
class Record:
    idx: int           # position in the context window (stable record id)
    user: int
    date: date
    text: str
    gold: Optional[str] = None   # ONLY populated from the labeled column, for test/eval code


_LINE = re.compile(
    r"Date:\s*(?P<date>.+?)\s*\|\|\s*User:\s*(?P<user>\d+)\s*\|\|\s*Instance:\s*(?P<text>.*?)"
    r"(?:\s*\|\|\s*Label:\s*(?P<label>.+?))?\s*$"
)
_DATE_FORMATS = ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%m/%d/%Y", "%d %b %Y", "%d %B %Y")


def parse_date(s: str) -> date:
    s = s.strip()
    for f in _DATE_FORMATS:
        try:
            return datetime.strptime(s, f).date()
        except ValueError:
            pass
    raise ValueError(f"Unrecognized date: {s!r}")


def parse_context(text: str, with_labels: bool = False, min_parse_rate: float = 0.98) -> list[Record]:
    """Parse a context window. `with_labels=True` must only be used by test/eval code."""
    cand = [ln for ln in text.splitlines() if "User:" in ln and "Instance:" in ln]
    out: list[Record] = []
    for ln in cand:
        m = _LINE.search(ln)
        if not m:
            continue
        gold = None
        if m.group("label") is not None:
            if with_labels:
                gold = normalize_label(m.group("label"))
            else:
                raise ValueError("Label field found in a context parsed as unlabeled: refusing (gold isolation).")
        elif with_labels:
            raise ValueError(f"Expected a label on line: {ln[:120]!r}")
        out.append(Record(len(out), int(m.group("user")), parse_date(m.group("date")), m.group("text"), gold))
    if not cand or len(out) / len(cand) < min_parse_rate:
        raise ValueError(f"Parsed {len(out)}/{len(cand)} candidate lines; line format assumption is wrong.")
    return out


def check_alignment(unlabeled: list[Record], labeled: list[Record]) -> None:
    """The labeled and unlabeled columns must describe the same records in the same order."""
    if len(unlabeled) != len(labeled):
        raise ValueError(f"Record count mismatch: {len(unlabeled)} vs {len(labeled)}")
    for a, b in zip(unlabeled, labeled):
        if (a.user, a.date, a.text) != (b.user, b.date, b.text):
            raise ValueError(f"Record {a.idx} differs between labeled and unlabeled context")
