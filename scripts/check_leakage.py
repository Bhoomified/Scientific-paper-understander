#!/usr/bin/env python
"""Check that no paper (id or normalised title) appears in more than one split.

A key leaks when it occurs in two splits of the same dataset, or in a test split of one dataset and a
train/dev split of any dataset. CSAbstruct has no ids or titles, so abstracts are keyed by their text;
SciFact claims by their text. SciTLDR's three variants share splits and are treated as one dataset.

    python scripts/check_leakage.py --write   # write data/leakage_exclusions.json (run once after download)
    python scripts/check_leakage.py           # verify: exit 1 if leaks remain after exclusions

Loaders drop excluded items from train/dev only, so official test sets are untouched.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from papertrace.common import leakage as L

ROOT = Path(__file__).resolve().parents[1]


def _jsonl(path: Path):
    with path.open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def collect(root: Path) -> tuple[list[tuple[str, str, set[str]]], list[str]]:
    """Every item as ``(dataset, split, keys)`` plus notes about missing files."""
    items: list[tuple[str, str, set[str]]] = []
    notes: list[str] = []

    def need(p: Path) -> bool:
        if not p.exists():
            notes.append(f"missing {p}")
        return p.exists()

    for split in ("train", "dev", "test"):
        p = root / "csabstruct" / f"{split}.jsonl"
        if need(p):
            items += [("csabstruct", split, L.csabstruct_keys(r)) for r in _jsonl(p)]
        for variant in ("A", "AIC", "FullText"):
            p = root / "scitldr" / variant / f"{split}.jsonl"
            if need(p):
                items += [("scitldr", split, L.scitldr_keys(r)) for r in _jsonl(p)]
        p = root / "qasper" / f"qasper-{split}-v0.3.json"
        if need(p):
            items += [("qasper", split, L.qasper_keys(pid, v)) for pid, v in json.loads(p.read_text()).items()]
    sf = root / "scifact" / "data"
    if need(sf / "claims_train.jsonl"):
        # PaperTrace splits SciFact's labelled train claims by id (id % 10 == 0 -> dev); official dev = test.
        for r in _jsonl(sf / "claims_train.jsonl"):
            items.append(("scifact", "dev" if int(r["id"]) % 10 == 0 else "train", L.scifact_keys(r)))
    if need(sf / "claims_dev.jsonl"):
        items += [("scifact", "test", L.scifact_keys(r)) for r in _jsonl(sf / "claims_dev.jsonl")]
    return items, notes


def find_leaks(items: list[tuple[str, str, set[str]]]) -> dict[str, list[str]]:
    owners: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for ds, split, keys in items:
        for k in keys:
            owners[k].add((ds, split))
    leaks = {}
    for k, where in owners.items():
        by_ds: dict[str, set[str]] = defaultdict(set)
        for ds, split in where:
            by_ds[ds].add(split)
        within = any(len(s) > 1 for s in by_ds.values())
        cross = any(s == "test" for _, s in where) and any(s != "test" for _, s in where)
        if within or cross:
            leaks[k] = sorted(f"{ds}/{s}" for ds, s in where)
    return leaks


def apply_exclusions(items, exclude: set[str]):
    return [(ds, split, keys) for ds, split, keys in items if split == "test" or keys.isdisjoint(exclude)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--write", action="store_true", help="write the exclusion list for leaked train/dev items")
    ap.add_argument("--report", default=str(ROOT / "results" / "leakage_report.json"))
    args = ap.parse_args(argv)
    items, notes = collect(Path(args.root))
    for n in notes:
        print(f"note: {n}")
    if not items:
        print("no datasets found; run `make data` first", file=sys.stderr)
        return 2
    raw_leaks = find_leaks(items)
    path = L.exclusions_path()
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"exclude": sorted(raw_leaks), "note": "drop from train/dev only"}, indent=1))
        print(f"wrote {len(raw_leaks)} exclusion keys to {path}")
    exclude = set(json.loads(path.read_text())["exclude"]) if path.exists() else set()
    kept = apply_exclusions(items, exclude)
    remaining = find_leaks(kept)
    dropped = defaultdict(int)
    for ds, split, keys in items:
        if split != "test" and not keys.isdisjoint(exclude):
            dropped[f"{ds}/{split}"] += 1
    counts = defaultdict(int)
    for ds, split, _ in kept:
        counts[f"{ds}/{split}"] += 1
    by_pair = defaultdict(int)
    for where in raw_leaks.values():
        by_pair[" & ".join(where)] += 1
    report = {"items_per_split_after_exclusion": dict(sorted(counts.items())),
              "leaking_keys_before_exclusion": len(raw_leaks), "leaks_by_split_pair": dict(by_pair),
              "items_dropped_from_train_dev": dict(sorted(dropped.items())),
              "leaks_remaining": len(remaining), "remaining_examples": dict(list(remaining.items())[:20]),
              "missing": notes}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(raw_leaks)} leaking keys found; {sum(dropped.values())} train/dev items excluded; "
          f"{len(remaining)} leaks remain")
    if remaining:
        print("LEAKAGE remains (run with --write, or inspect the report)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
