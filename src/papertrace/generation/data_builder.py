"""Build the M3 supervised fine-tuning data.

(a) SciTLDR: paragraphs -> ``{"tldr": ...}``; (b) QASPER: question + evidence and distractor paragraphs ->
``{"answer": ..., "cites": [...]}``; (c) silver cards from ``scripts/build_silver.py`` when present.

    python -m papertrace.generation.data_builder --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from papertrace.common.config import resolve_path
from papertrace.common.io import read_json, read_jsonl, write_jsonl
from papertrace.common.leakage import is_excluded, qasper_keys, scitldr_keys, split_from_path
from papertrace.common.logging import get_logger
from papertrace.common.schema import Paragraph
from papertrace.common.text import normalize_text
from papertrace.generation.prompts import build_qa_prompt, build_tldr_prompt
from papertrace.parsing.paragraphs import paragraphs_from_sentences
from papertrace.retrieval.dataset import FLOAT_EVIDENCE, qasper_paragraphs
from papertrace.retrieval.negatives import bm25_scores

log = get_logger(__name__)


def tldr_examples(path: str | Path, limit: int | None = None, max_paragraphs: int = 12) -> list[dict]:
    out = []
    split = split_from_path(path)
    for r in read_jsonl(path, required_keys=("source", "target", "paper_id"), limit=limit):
        if is_excluded(scitldr_keys(r), split):
            continue
        paras = paragraphs_from_sentences(r["source"], 4)[:max_paragraphs]
        if not paras:
            continue
        prompt = build_tldr_prompt(paras, r.get("title", ""))
        for t in r["target"][:3]:
            if t.strip():
                out.append({"task": "tldr", "paper_id": r["paper_id"], "prompt": prompt.text,
                            "target": json.dumps({"tldr": normalize_text(t)})})
    return out


def _qasper_answer(a: dict) -> str | None:
    if a.get("unanswerable"):
        return None
    if a.get("free_form_answer"):
        return a["free_form_answer"].strip()
    if a.get("extractive_spans"):
        return "; ".join(s.strip() for s in a["extractive_spans"] if s.strip())
    if a.get("yes_no") is not None:
        return "Yes." if a["yes_no"] else "No."
    return None


def qa_examples(path: str | Path, limit: int | None = None, n_distractors: int = 6, seed: int = 0) -> list[dict]:
    """Evidence paragraphs plus BM25-ranked distractors, shuffled and renumbered P1..Pn."""
    rng = random.Random(seed)
    split = split_from_path(path)
    out = []
    for i, (pid, paper) in enumerate(read_json(path).items()):
        if limit is not None and i >= limit:
            break
        if is_excluded(qasper_keys(pid, paper), split):
            continue
        paras = qasper_paragraphs(paper)
        texts = [t for _, t in paras]
        for qa in paper.get("qas", []):
            for ans in qa.get("answers", [])[:1]:
                a = ans.get("answer", {})
                answer = _qasper_answer(a)
                ev = {normalize_text(e) for e in a.get("evidence", []) if not FLOAT_EVIDENCE.match(e)}
                ev_idx = [j for j, t in enumerate(texts) if t in ev]
                if not answer or not ev_idx:
                    continue
                scores = bm25_scores(qa["question"], texts)
                distract = [j for j in sorted(range(len(texts)), key=lambda j: -scores[j]) if j not in ev_idx][:n_distractors]
                chosen = ev_idx + distract
                rng.shuffle(chosen)
                plist = [Paragraph(id=f"P{k + 1}", section=paras[j][0], text=texts[j]) for k, j in enumerate(chosen)]
                cites = [f"P{k + 1}" for k, j in enumerate(chosen) if j in ev_idx]
                prompt = build_qa_prompt(qa["question"], plist)
                out.append({"task": "qa", "paper_id": pid, "prompt": prompt.text,
                            "target": json.dumps({"answer": answer, "cites": cites})})
    return out


def silver_examples(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        log.info("no silver cards at %s (run scripts/build_silver.py with an LLM endpoint)", path)
        return []
    return [{"task": "card", **r} for r in read_jsonl(path, required_keys=("prompt", "target"))]


def build(out_dir: str | Path, scitldr_dir: str = "data/raw/scitldr/AIC", qasper_dir: str = "data/raw/qasper",
          silver: str = "data/silver/cards.jsonl", limit: int | None = None, seed: int = 0) -> dict:
    out_dir = resolve_path(out_dir)
    sizes = {}
    for split, qsplit in (("train", "train"), ("dev", "dev")):
        rows = tldr_examples(resolve_path(f"{scitldr_dir}/{split}.jsonl"), limit)
        qpath = resolve_path(f"{qasper_dir}/qasper-{qsplit}-v0.3.json")
        if qpath.exists():
            rows += qa_examples(qpath, limit, seed=seed)
        if split == "train":
            rows += silver_examples(resolve_path(silver))
        random.Random(seed).shuffle(rows)
        write_jsonl(out_dir / f"{split}.jsonl", rows)
        sizes[split] = {t: sum(r["task"] == t for r in rows) for t in ("tldr", "qa", "card")}
    log.info("SFT data written to %s: %s", out_dir, sizes)
    return sizes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build M3 SFT data")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    build(args.out, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
