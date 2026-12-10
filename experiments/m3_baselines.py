"""Table 4 - M3 baselines on SciTLDR-A test: lead-1 sentence and extractive-via-M2 (ROUGE, max and mean over refs)."""

from __future__ import annotations

import numpy as np

from experiments._util import CHECKPOINTS, results_dir
from papertrace.common.io import read_jsonl, write_csv, write_jsonl
from papertrace.common.metrics import rouge_multi_ref
from papertrace.common.text import normalize_text
from papertrace.generation.prompts import FIELD_QUERIES
from papertrace.retrieval.search import DenseScorer, Retriever

KEYS = [f"{r}_{a}" for r in ("rouge1", "rouge2", "rougeL") for a in ("max", "mean")]


def run(subset: int | None = None, path: str = "data/raw/scitldr/A/test.jsonl",
        m2_checkpoint=CHECKPOINTS / "m2_tiny") -> list[dict]:
    """The extractive baseline picks the abstract sentence M2 ranks highest for the TLDR field query
    (the same scoring ``ExtractiveGenerator`` uses inside the pipeline)."""
    rows_in = read_jsonl(path, limit=subset)
    retr = Retriever(DenseScorer.load(m2_checkpoint))
    preds: dict[str, list[str]] = {"lead_1": [], "extractive_m2": []}
    refs = []
    for r in rows_in:
        sents = [normalize_text(s) for s in r["source"] if s.strip()]
        refs.append([t for t in r["target"] if t.strip()])
        preds["lead_1"].append(sents[0])
        preds["extractive_m2"].append(sents[int(np.argmax(retr.score_texts(FIELD_QUERIES["tldr"], sents)))])
    out = []
    for name, ps in preds.items():
        per = [rouge_multi_ref(p, rs) for p, rs in zip(ps, refs, strict=True)]
        out.append({"model": name, "n_papers": len(ps), **{k: float(np.mean([x[k] for x in per])) for k in KEYS}})
    write_csv(results_dir() / "m3_baselines_rouge.csv", out)
    write_jsonl(results_dir("errors") / "m3_extractive_samples.jsonl",
                [{"paper_id": r["paper_id"], "pred": p, "refs": rs}
                 for r, p, rs in list(zip(rows_in, preds["extractive_m2"], refs, strict=True))[:30]])
    return out
