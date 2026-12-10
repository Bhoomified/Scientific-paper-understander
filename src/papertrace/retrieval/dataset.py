"""Retrieval examples: SciTLDR oracle-sentence proxy (tiny/CI) and QASPER evidence paragraphs (full)."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from papertrace.common.io import DataFormatError, read_json, read_jsonl
from papertrace.common.leakage import is_excluded, qasper_keys, scitldr_keys, split_from_path
from papertrace.common.text import normalize_text

# Keyword rules that map a free-form question onto the card field it asks about.
FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "stated_limitations": ("limitation", "weakness", "drawback", "shortcoming", "fail", "future work"),
    "results": ("result", "perform", "accuracy", "score", "improve", "outperform", "f1", "bleu", "better",
                "how well", "gain", "state of the art", "state-of-the-art", "baseline"),
    "setup": ("dataset", "data set", "corpus", "corpora", "benchmark", "metric", "evaluat", "language",
              "annotat", "size", "how many", "split", "hyperparameter"),
    "method": ("model", "method", "architecture", "approach", "algorithm", "feature", "layer", "train",
               "embedding", "network", "how do", "how does", "how is", "how are", "technique"),
    "objective": ("goal", "aim", "task", "problem", "purpose", "motivat", "why"),
}
FLOAT_EVIDENCE = re.compile(r"^FLOAT SELECTED", re.I)


def infer_field(question: str) -> str | None:
    """Return the first card field whose keywords occur in the question (rules are ordered)."""
    q = question.lower()
    for name, keys in FIELD_KEYWORDS.items():
        if any(k in q for k in keys):
            return name
    return None


@dataclass
class RetrievalExample:
    qid: str
    paper_id: str
    query: str
    cand_ids: list[str]
    candidates: list[str]
    positives: set[str]
    field: str | None = None
    meta: dict = dataclasses.field(default_factory=dict)

    def text_of(self, cid: str) -> str:
        return self.candidates[self.cand_ids.index(cid)]


def load_scitldr_proxy(path: str | Path, limit: int | None = None, query_index: int = 0) -> list[RetrievalExample]:
    """Query = gold TLDR, positive = oracle source sentence (``source_labels == 1``), candidates = other sentences."""
    out = []
    split = split_from_path(path)
    for row in read_jsonl(path, required_keys=("source", "source_labels", "target", "paper_id"), limit=limit):
        if is_excluded(scitldr_keys(row), split):
            continue
        src, labels = row["source"], row["source_labels"]
        if len(src) != len(labels):
            raise DataFormatError(f"{path}: {row['paper_id']} has mismatched source/labels")
        targets = [t for t in row["target"] if t.strip()]
        if not targets or 1 not in labels:
            continue
        ids = [f"S{i}" for i in range(len(src))]
        out.append(RetrievalExample(
            qid=row["paper_id"], paper_id=row["paper_id"], query=normalize_text(targets[min(query_index, len(targets) - 1)]),
            cand_ids=ids, candidates=[normalize_text(s) or "." for s in src],
            positives={ids[i] for i, lab in enumerate(labels) if lab == 1}, field="tldr",
            meta={"title": row.get("title", ""), "targets": targets},
        ))
    return out


def qasper_paragraphs(paper: dict) -> list[tuple[str, str]]:
    """``[(section, paragraph_text)]`` for one QASPER paper, empty paragraphs removed."""
    out = []
    for sec in paper.get("full_text", []):
        for para in sec.get("paragraphs", []):
            if para and para.strip():
                out.append((sec.get("section_name") or "", normalize_text(para)))
    return out


def load_qasper(path: str | Path, limit: int | None = None) -> list[RetrievalExample]:
    """One example per answerable question whose evidence matches at least one text paragraph."""
    data = read_json(path)
    split = split_from_path(path)
    out = []
    for n_paper, (pid, paper) in enumerate(data.items()):
        if limit is not None and n_paper >= limit:
            break
        if is_excluded(qasper_keys(pid, paper), split):
            continue
        paras = qasper_paragraphs(paper)
        texts = [t for _, t in paras]
        index = {t: i for i, t in enumerate(texts)}
        ids = [f"P{i + 1}" for i in range(len(texts))]
        for qa in paper.get("qas", []):
            positives: set[str] = set()
            for ans in qa.get("answers", []):
                a = ans.get("answer", {})
                if a.get("unanswerable"):
                    continue
                for ev in a.get("evidence", []):
                    ev = normalize_text(ev)
                    if ev and not FLOAT_EVIDENCE.match(ev) and ev in index:
                        positives.add(ids[index[ev]])
            if positives:
                out.append(RetrievalExample(qid=qa["question_id"], paper_id=pid, query=qa["question"],
                                            cand_ids=ids, candidates=texts, positives=positives,
                                            field=infer_field(qa["question"]),
                                            meta={"sections": [s for s, _ in paras], "title": paper.get("title", "")}))
    return out


def load_examples(source: str, path: str | Path, limit: int | None = None) -> list[RetrievalExample]:
    if source == "scitldr":
        return load_scitldr_proxy(path, limit)
    if source == "qasper":
        return load_qasper(path, limit)
    raise ValueError(f"unknown retrieval data source {source!r}")


def positive_texts(examples: Sequence[RetrievalExample]) -> list[str]:
    """First positive passage of each example (the training target)."""
    return [ex.text_of(sorted(ex.positives)[0]) for ex in examples]
