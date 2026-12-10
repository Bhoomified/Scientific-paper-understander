"""Split-leakage keys and the exclusion list applied by every data loader.

``scripts/check_leakage.py --write`` finds papers that occur in more than one split (within a dataset, or a
test paper of one dataset inside a training split of another) and writes their keys to
``data/leakage_exclusions.json``. Loaders drop excluded items from *train and dev* only, so official test
sets stay intact and comparable with published numbers.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from papertrace.common.text import normalize_title

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "data" / "leakage_exclusions.json"


def text_key(prefix: str, text: str) -> str:
    return f"{prefix}:{hashlib.sha1(normalize_title(text).encode()).hexdigest()[:16]}"


def csabstruct_keys(row: dict) -> set[str]:
    return {text_key("abstract", " ".join(row["sentences"]))}


def scitldr_keys(row: dict) -> set[str]:
    keys = {f"openreview:{row['paper_id']}"}
    if row.get("title"):
        keys.add(f"title:{normalize_title(row['title'])}")
    return keys


def qasper_keys(paper_id: str, paper: dict) -> set[str]:
    keys = {f"arxiv:{paper_id}"}
    if paper.get("title"):
        keys.add(f"title:{normalize_title(paper['title'])}")
    return keys


def scifact_keys(row: dict) -> set[str]:
    return {text_key("claim", row["claim"])}


def exclusions_path() -> Path:
    return Path(os.environ.get("PAPERTRACE_EXCLUSIONS", DEFAULT_PATH))


@lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> frozenset[str]:
    return frozenset(json.loads(Path(path).read_text()).get("exclude", []))


def excluded_keys() -> frozenset[str]:
    p = exclusions_path()
    if not p.exists():
        return frozenset()
    return _load(str(p), p.stat().st_mtime)


def is_excluded(keys: set[str], split: str) -> bool:
    """True when an item of a non-test split shares a key with the exclusion list."""
    if split == "test":
        return False
    ex = excluded_keys()
    return bool(ex) and not keys.isdisjoint(ex)


def split_from_path(path: str | Path) -> str:
    """Infer ``train``/``dev``/``test`` from a dataset file name (unknown -> ``train``, the safe side)."""
    name = Path(path).name.lower()
    for split in ("test", "dev", "train"):
        if split in name:
            return split
    return "train"
