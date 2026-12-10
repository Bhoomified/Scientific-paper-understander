"""Apply a trained M1 checkpoint to paragraphs: sentence roles averaged into paragraph role probabilities."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from papertrace.common.schema import Paragraph
from papertrace.common.text import split_sentences
from papertrace.roles.dataset import Document
from papertrace.roles.model import RoleClassifier, load_checkpoint
from papertrace.roles.train import predict_docs


class RolePredictor:
    def __init__(self, model: RoleClassifier, tokenizer, labels: Sequence[str], max_sentence_tokens: int = 64,
                 max_sentences: int = 40, batch_size: int = 32):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.labels = list(labels)
        self.max_sentence_tokens = max_sentence_tokens
        self.max_sentences = max_sentences
        self.batch_size = batch_size

    @classmethod
    def load(cls, checkpoint_dir: str | Path, **kwargs) -> RolePredictor:
        model, tokenizer, meta = load_checkpoint(checkpoint_dir)
        max_tokens = meta["config"]["model"].get("max_sentence_tokens", 64)
        return cls(model, tokenizer, meta["labels"], max_tokens, **kwargs)

    @torch.no_grad()
    def predict_sentences(self, documents: Sequence[Sequence[str]]) -> list[np.ndarray]:
        """Role probabilities for each sentence of each document (context = the document)."""
        docs = [Document(str(i), list(sents) or [""]) for i, sents in enumerate(documents)]
        return predict_docs(self.model, docs, self.tokenizer, self.max_sentence_tokens, self.batch_size)

    def predict(self, paragraphs: Sequence[Paragraph]) -> list[Paragraph]:
        """Return copies of ``paragraphs`` with ``role_probs`` = mean of their sentence distributions."""
        sentence_lists = []
        for p in paragraphs:
            sents = split_sentences(p.text) or [p.text]
            sentence_lists.append(sents[: self.max_sentences])
        probs = self.predict_sentences(sentence_lists)
        out = []
        for p, pr in zip(paragraphs, probs, strict=True):
            mean = pr.mean(axis=0)
            out.append(p.model_copy(update={"role_probs": {lab: float(v) for lab, v in zip(self.labels, mean, strict=True)}}))
        return out
