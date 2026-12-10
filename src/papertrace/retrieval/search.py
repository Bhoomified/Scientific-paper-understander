"""In-paper evidence search: dense (or lexical) scores plus an optional role prior.

``s(q, p) = sim(q, p) / tau + lambda * log P(role(p) | field(q))``. Papers have fewer than
1,000 paragraphs, so a NumPy matrix product is enough (no ANN index).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from papertrace.common.config import resolve_path
from papertrace.common.schema import Paragraph
from papertrace.retrieval.baselines import BM25Scorer, TfidfScorer
from papertrace.retrieval.model import BiEncoder, load_checkpoint
from papertrace.retrieval.role_prior import RolePrior


class DenseScorer:
    """Cosine similarity between L2-normalised bi-encoder vectors, with an embedding cache."""

    name = "dense"

    def __init__(self, model: BiEncoder, tokenizer, max_length: int = 64, cache_size: int = 20000):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_size = cache_size

    @classmethod
    def load(cls, checkpoint_dir: str | Path) -> DenseScorer:
        model, tok, meta = load_checkpoint(checkpoint_dir)
        return cls(model, tok, meta["config"]["model"].get("max_tokens", 64))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts with an LRU cache; vectors needed by this call are collected before any eviction."""
        if not texts:
            return np.zeros((0, self.model.out_dim))
        keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
        found: dict[str, np.ndarray] = {}
        for k in keys:
            if k in self.cache:
                self.cache.move_to_end(k)
                found[k] = self.cache[k]
        missing = list({k: i for i, k in enumerate(keys) if k not in found}.values())
        if missing:
            vecs = self.model.encode([texts[i] for i in missing], self.tokenizer, self.max_length).numpy()
            for i, v in zip(missing, vecs, strict=True):
                found[keys[i]] = v
                self.cache[keys[i]] = v
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return np.stack([found[k] for k in keys])

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        q = self.model.encode([query], self.tokenizer, self.max_length).numpy()[0]
        return self.embed(texts) @ q


class Retriever:
    def __init__(self, scorer, role_prior: RolePrior | None = None, lam: float = 0.0, tau: float = 0.05):
        self.scorer = scorer
        self.role_prior = role_prior
        self.lam = lam
        # Temperature only rescales cosine similarities; lexical scores are used as they are.
        self.tau = tau if getattr(scorer, "name", "") == "dense" else 1.0

    @property
    def name(self) -> str:
        base = getattr(self.scorer, "name", "custom")
        return f"{base}+prior" if self.role_prior is not None and self.lam > 0 else base

    def score_texts(self, query: str, texts: Sequence[str], field: str | None = None,
                    role_probs: Sequence[dict | None] | None = None) -> np.ndarray:
        s = np.asarray(self.scorer.score(query, texts), dtype=float) / self.tau
        if self.role_prior is not None and self.lam > 0 and field is not None and role_probs is not None:
            s = s + self.lam * np.array([self.role_prior.log_prior(field, rp) for rp in role_probs])
        return s

    def search(self, query: str, paragraphs: Sequence[Paragraph], field: str | None = None,
               k: int = 10) -> list[tuple[str, float]]:
        if not paragraphs:
            return []
        s = self.score_texts(query, [p.text for p in paragraphs], field, [p.role_probs for p in paragraphs])
        order = np.argsort(-s, kind="stable")[:k]
        return [(paragraphs[i].id, float(s[i])) for i in order]


def load_retriever(cfg: dict) -> Retriever:
    """Build a retriever from the ``retriever`` block of the pipeline config."""
    backend = cfg.get("backend", "dense")
    if backend == "dense":
        scorer = DenseScorer.load(resolve_path(cfg["checkpoint"]))
    elif backend == "bm25":
        scorer = BM25Scorer()
    elif backend == "tfidf":
        scorer = TfidfScorer()
    else:
        raise ValueError(f"unknown retriever backend {backend!r}")
    prior = None
    if cfg.get("role_prior") and cfg.get("role_prior_path"):
        path = resolve_path(cfg["role_prior_path"])
        if not path.exists():
            raise FileNotFoundError(f"role prior not found: {path} (train M2 or set role_prior: false)")
        prior = RolePrior.load(path)
    lam = 0.0
    if prior is not None:
        lam = prior.lam if prior.lam is not None else float(cfg.get("lambda", 0.0))
    return Retriever(scorer, prior, lam, float(cfg.get("tau", 0.05)))
