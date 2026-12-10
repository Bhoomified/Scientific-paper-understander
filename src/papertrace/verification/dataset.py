"""Verification pairs: SciTLDR synthetic errors (tiny/CI proxy), SciFact and MNLI (full)."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from papertrace.common.config import resolve_path
from papertrace.common.io import read_jsonl
from papertrace.common.leakage import is_excluded, scifact_keys, scitldr_keys, split_from_path
from papertrace.common.text import normalize_text
from papertrace.verification.synthetic import harvest_names, perturb


@dataclass
class VerificationExample:
    claim: str
    evidence: str
    label: int  # 1 = supported, 0 = unsupported
    error_type: str = "none"
    paper_id: str = ""


def _scitldr_rows(path: str | Path, limit: int | None = None) -> list[dict]:
    split = split_from_path(path)
    rows = read_jsonl(path, required_keys=("source", "target", "paper_id"), limit=limit)
    return [r for r in rows if not is_excluded(scitldr_keys(r), split)]


def names_from_scitldr(path: str | Path, limit: int | None = None, min_count: int = 2) -> list[str]:
    """Harvest entity names from a (training) split only, so swaps never leak test papers."""
    texts = []
    for r in _scitldr_rows(path, limit):
        texts.extend(r["target"])
        texts.extend(r["source"])
        texts.append(r.get("title", ""))
    return harvest_names(texts, min_count=min_count)


def build_scitldr_examples(path: str | Path, names: Sequence[str], seed: int = 0, limit: int | None = None,
                           max_positives: int = 2, error_types: Sequence[str] = ("number", "entity", "negation",
                                                                                 "comparative", "unrelated"),
                           max_evidence_sentences: int = 12) -> list[VerificationExample]:
    """Claim = gold TLDR, evidence = abstract. Negatives: perturbed TLDRs and other papers' TLDRs."""
    rng = random.Random(seed)
    rows = _scitldr_rows(path, limit)
    out: list[VerificationExample] = []
    for i, r in enumerate(rows):
        targets = [normalize_text(t) for t in r["target"] if t.strip()]
        if not targets:
            continue
        evidence = normalize_text(" ".join(r["source"][:max_evidence_sentences]))
        pid = r["paper_id"]
        for t in targets[:max_positives]:
            out.append(VerificationExample(t, evidence, 1, "none", pid))
        base = targets[0]
        for kind in error_types:
            if kind == "unrelated":
                if len(rows) < 2:
                    continue
                j = rng.choice([k for k in range(len(rows)) if k != i])
                other = [t for t in rows[j]["target"] if t.strip()]
                if other:
                    out.append(VerificationExample(normalize_text(other[0]), evidence, 0, "unrelated", pid))
            else:
                bad = perturb(base, kind, rng, names)
                if bad:
                    out.append(VerificationExample(bad, evidence, 0, kind, pid))
    return out


def load_scifact(claims_path: str | Path, corpus_path: str | Path, limit: int | None = None,
                 part: str | None = None, dev_mod: int = 10) -> list[VerificationExample]:
    """SUPPORT -> supported; CONTRADICT or cited-but-no-evidence -> unsupported.

    SciFact's official test claims are unlabelled, so PaperTrace evaluates on the official dev claims and
    splits the official train claims by id: ``part="dev"`` keeps ``id % dev_mod == 0``, ``"train"`` the rest.
    """
    corpus = {int(d["doc_id"]): d for d in read_jsonl(corpus_path, required_keys=("doc_id", "abstract"))}
    out = []
    for c in read_jsonl(claims_path, required_keys=("claim",), limit=limit):
        if part in ("train", "dev"):
            if (int(c.get("id", 0)) % dev_mod == 0) != (part == "dev"):
                continue
            if is_excluded(scifact_keys(c), part):
                continue
        evidence = c.get("evidence") or {}
        if evidence:
            for doc_id, sets in evidence.items():
                doc = corpus.get(int(doc_id))
                if doc is None:
                    continue
                for s in sets:
                    sents = " ".join(doc["abstract"][i] for i in s["sentences"] if i < len(doc["abstract"]))
                    label = 1 if s["label"].upper() == "SUPPORT" else 0
                    out.append(VerificationExample(c["claim"], normalize_text(sents), label,
                                                   "none" if label else "contradict", str(doc_id)))
        else:
            for doc_id in c.get("cited_doc_ids", [])[:1]:
                doc = corpus.get(int(doc_id))
                if doc:
                    out.append(VerificationExample(c["claim"], normalize_text(" ".join(doc["abstract"][:8])), 0,
                                                   "no_evidence", str(doc_id)))
    return out


def load_mnli(split: str, limit: int | None = None) -> list[VerificationExample]:  # pragma: no cover - needs network
    """MNLI via ``datasets`` (full mode baseline): entailment -> supported, otherwise unsupported."""
    from datasets import load_dataset

    ds = load_dataset("nyu-mll/glue", "mnli", split=split)
    out = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        out.append(VerificationExample(row["hypothesis"], row["premise"], int(row["label"] == 0),
                                       "none" if row["label"] == 0 else "nli_other"))
    return out


def build_split(data_cfg: dict, split: str, seed: int = 0, limit: int | None = None) -> list[VerificationExample]:
    """Concatenate the sources listed in ``data_cfg["sources"]`` for one split."""
    out: list[VerificationExample] = []
    names: list[str] | None = None
    for src in data_cfg["sources"]:
        if src == "scitldr":
            sc = data_cfg["scitldr"]
            if names is None:
                names = names_from_scitldr(resolve_path(sc["train"]), limit)
            out += build_scitldr_examples(resolve_path(sc[split]), names, seed + {"train": 0, "dev": 1, "test": 2}[split], limit,
                                          sc.get("max_positives", 2))
        elif src == "scifact":
            sf = data_cfg["scifact"]
            out += load_scifact(resolve_path(sf[split]), resolve_path(sf["corpus"]), limit,
                                part=split if split != "test" else None)
        elif src == "mnli":
            out += load_mnli({"train": "train", "dev": "validation_matched", "test": "validation_mismatched"}[split], limit)
        else:
            raise ValueError(f"unknown verification source {src!r}")
    return out


def summarize(examples: Sequence[VerificationExample]) -> dict:
    return {"n": len(examples), "positives": sum(e.label for e in examples),
            "by_type": dict(Counter(e.error_type for e in examples))}
