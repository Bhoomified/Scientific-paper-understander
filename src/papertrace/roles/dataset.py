"""CSAbstruct loading, class weights and batching for the role classifier."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from papertrace.common.io import DataFormatError, read_jsonl
from papertrace.common.leakage import csabstruct_keys, is_excluded, split_from_path
from papertrace.common.schema import ROLES

LABELS: list[str] = list(ROLES)
LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}


@dataclass
class Document:
    """A sequence of sentences (an abstract or a paragraph) with optional gold role ids."""

    doc_id: str
    sentences: list[str]
    labels: list[int] | None = None


def load_csabstruct(path: str | Path, limit: int | None = None, split: str | None = None) -> list[Document]:
    """Load a CSAbstruct split (``{"abstract_id", "sentences", "labels"}`` per line).

    Train/dev abstracts listed in the leakage exclusion file (duplicates of test abstracts) are dropped.
    """
    split = split or split_from_path(path)
    docs = []
    for row in read_jsonl(path, required_keys=("sentences", "labels"), limit=limit):
        if is_excluded(csabstruct_keys(row), split):
            continue
        sents, labels = row["sentences"], row["labels"]
        if len(sents) != len(labels):
            raise DataFormatError(f"{path}: abstract {row.get('abstract_id')} has {len(sents)} sentences "
                                  f"but {len(labels)} labels")
        try:
            ids = [LABEL2ID[str(lab).lower()] for lab in labels]
        except KeyError as exc:
            raise DataFormatError(f"{path}: unknown label {exc}") from exc
        if sents:
            docs.append(Document(str(row.get("abstract_id", len(docs))), list(sents), ids))
    return docs


def label_counts(docs: Sequence[Document]) -> Counter:
    c: Counter = Counter()
    for d in docs:
        c.update(d.labels or [])
    return c


def class_weights(docs: Sequence[Document], n_classes: int = len(LABELS)) -> torch.Tensor:
    """w_c proportional to 1/sqrt(freq_c), rescaled to mean 1 (unseen classes get the max weight)."""
    counts = label_counts(docs)
    freqs = torch.tensor([counts.get(i, 0) for i in range(n_classes)], dtype=torch.float)
    w = torch.where(freqs > 0, 1.0 / torch.sqrt(freqs.clamp(min=1)), torch.zeros_like(freqs))
    if (freqs == 0).any():
        w[freqs == 0] = w.max() if w.max() > 0 else 1.0
    return w * (n_classes / w.sum())


def iterate_batches(docs: Sequence[Document], batch_size: int, shuffle: bool = False,
                    seed: int = 0) -> Iterator[list[Document]]:
    order = list(range(len(docs)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for i in range(0, len(order), batch_size):
        yield [docs[j] for j in order[i : i + batch_size]]


def collate(docs: Sequence[Document], tokenizer, max_sentence_tokens: int) -> dict[str, torch.Tensor]:
    """Flatten sentences for the sentence encoder and keep a (B, S) index for the context layer.

    ``doc_index[b, s]`` is the row of sentence ``s`` of document ``b`` in the flat batch (-1 = padding);
    ``labels`` uses -100 for padding so cross-entropy ignores it.
    """
    flat: list[str] = []
    max_s = max(len(d.sentences) for d in docs)
    doc_index = torch.full((len(docs), max_s), -1, dtype=torch.long)
    labels = torch.full((len(docs), max_s), -100, dtype=torch.long)
    for b, d in enumerate(docs):
        for s, sent in enumerate(d.sentences):
            doc_index[b, s] = len(flat)
            flat.append(sent)
            if d.labels is not None:
                labels[b, s] = d.labels[s]
    enc = tokenizer(flat, max_length=max_sentence_tokens)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "doc_index": doc_index,
            "labels": labels}
