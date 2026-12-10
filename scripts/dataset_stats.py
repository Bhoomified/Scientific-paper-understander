"""Describe the datasets as the loaders see them (after leakage exclusion) and write ``results/data_stats.csv``.

One row per (dataset, split, statistic). ``scripts/make_figures.py`` turns it into the dataset table of the report.

    python scripts/dataset_stats.py            # all datasets present under data/raw
    python scripts/dataset_stats.py --data-root data/raw --out results/data_stats.csv
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from papertrace.common.io import read_jsonl, write_csv  # noqa: E402
from papertrace.common.logging import get_logger  # noqa: E402
from papertrace.common.text import tokenize  # noqa: E402
from papertrace.retrieval.dataset import load_qasper, load_scitldr_proxy  # noqa: E402
from papertrace.roles.dataset import LABELS, label_counts, load_csabstruct  # noqa: E402
from papertrace.verification.dataset import load_scifact  # noqa: E402

log = get_logger("dataset_stats")
SPLITS = ("train", "dev", "test")


def _row(dataset: str, split: str, stat: str, value: float) -> dict:
    return {"dataset": dataset, "split": split, "statistic": stat, "value": round(float(value), 4)}


def csabstruct_stats(root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        docs = load_csabstruct(root / "csabstruct" / f"{split}.jsonl", split=split)
        counts = label_counts(docs)
        n_sent = sum(counts.values())
        rows += [_row("CSAbstruct", split, "abstracts", len(docs)), _row("CSAbstruct", split, "sentences", n_sent),
                 _row("CSAbstruct", split, "sentences per abstract", n_sent / max(len(docs), 1))]
        rows += [_row("CSAbstruct", split, f"share {lab}", counts.get(i, 0) / max(n_sent, 1))
                 for i, lab in enumerate(LABELS)]
    return rows


def scitldr_stats(root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        raw = read_jsonl(root / "scitldr" / "A" / f"{split}.jsonl")
        proxy = load_scitldr_proxy(root / "scitldr" / "AIC" / f"{split}.jsonl")
        rows += [_row("SciTLDR-A", split, "papers", len(raw)),
                 _row("SciTLDR-A", split, "TLDRs per paper", np.mean([len(r["target"]) for r in raw])),
                 _row("SciTLDR-A", split, "words per TLDR", np.mean([len(tokenize(t)) for r in raw for t in r["target"]])),
                 _row("SciTLDR-AIC", split, "proxy queries", len(proxy)),
                 _row("SciTLDR-AIC", split, "candidate sentences per query",
                      np.mean([len(e.candidates) for e in proxy]) if proxy else 0)]
    return rows


def qasper_stats(root: Path) -> list[dict]:
    rows = []
    for split in SPLITS:
        ex = load_qasper(root / "qasper" / f"qasper-{split}-v0.3.json")
        rows += [_row("QASPER", split, "papers with evidence questions", len({e.paper_id for e in ex})),
                 _row("QASPER", split, "questions with paragraph evidence", len(ex)),
                 _row("QASPER", split, "candidate paragraphs per question", np.mean([len(e.candidates) for e in ex]) if ex else 0),
                 _row("QASPER", split, "share with multi-paragraph evidence",
                      np.mean([len(e.positives) > 1 for e in ex]) if ex else 0)]
    return rows


def scifact_stats(root: Path) -> list[dict]:
    d = root / "scifact" / "data"
    rows = []
    for split, path, part in (("train", "claims_train.jsonl", "train"), ("dev", "claims_train.jsonl", "dev"),
                              ("test", "claims_dev.jsonl", None)):
        ex = load_scifact(d / path, d / "corpus.jsonl", part=part)
        rows += [_row("SciFact", split, "claim-evidence pairs", len(ex)),
                 _row("SciFact", split, "share supported", np.mean([e.label for e in ex]) if ex else 0)]
    return rows


STATS: dict[str, tuple[str, Callable[[Path], list[dict]]]] = {
    "csabstruct": ("csabstruct/train.jsonl", csabstruct_stats),
    "scitldr": ("scitldr/AIC/train.jsonl", scitldr_stats),
    "qasper": ("qasper/qasper-train-v0.3.json", qasper_stats),
    "scifact": ("scifact/data/claims_train.jsonl", scifact_stats),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "data_stats.csv")
    args = ap.parse_args(argv)
    rows = []
    for name, (probe, fn) in STATS.items():
        if not (args.data_root / probe).exists():
            log.warning("%s not found under %s; run scripts/download_data.py", name, args.data_root)
            continue
        rows += fn(args.data_root)
    if not rows:
        log.error("no datasets found")
        return 1
    write_csv(args.out, rows)
    log.info("wrote %d statistics to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
