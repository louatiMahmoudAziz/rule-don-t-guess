"""Load the pinned official files prepared by scripts/fetch_data.py.

Layout of <data_dir>:
    manifest.json                          sha256 + source revision of every file
    pairs/oolong-pairs-<len>.json          official questions + gold answers (mit-oasys/oolong-pairs)
    contexts/trec_coarse_<len>.json        {"context_len", "context_window_id", "text", "text_with_labels"}
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(data_dir: Path) -> dict:
    man = json.loads((data_dir / "manifest.json").read_text())
    for rel, meta in man["files"].items():
        got = sha256(data_dir / Path(*rel.replace("\\", "/").split("/")))     # manifests written on Windows use "\\"
        if got != meta["sha256"]:
            raise ValueError(f"Checksum mismatch for {rel}")
    return man


def available_lengths(data_dir: Path) -> list[int]:
    return sorted(int(p.stem.rsplit("_", 1)[1]) for p in (data_dir / "contexts").glob("trec_coarse_*.json"))


def load_context(data_dir: Path, context_len: int) -> dict:
    return json.loads((data_dir / "contexts" / f"trec_coarse_{context_len}.json").read_text())


def load_official_pairs(data_dir: Path, context_len: int) -> list[dict]:
    """List of {"id", "question", "answer": ["(a, b)", ...], "type"}."""
    raw = json.loads((data_dir / "pairs" / f"oolong-pairs-{context_len}.json").read_text())
    return raw if isinstance(raw, list) else raw.get("questions", raw.get("data", raw))
