"""BM25 hard negatives: the highest-ranked non-positive candidate from the same paper."""

from __future__ import annotations

import random
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from papertrace.common.text import content_words
from papertrace.retrieval.dataset import RetrievalExample


def bm25_scores(query: str, texts: Sequence[str]) -> list[float]:
    corpus = [content_words(t) or ["_empty_"] for t in texts]
    return list(BM25Okapi(corpus).get_scores(content_words(query) or ["_empty_"]))


def bm25_hard_negative(example: RetrievalExample, rng: random.Random | None = None) -> str | None:
    """Text of the best BM25 candidate that is not a positive; random non-positive on ties at zero."""
    negatives = [i for i, cid in enumerate(example.cand_ids) if cid not in example.positives]
    if not negatives:
        return None
    scores = bm25_scores(example.query, example.candidates)
    best = max(negatives, key=lambda i: scores[i])
    if scores[best] <= 0 and rng is not None:
        best = rng.choice(negatives)
    return example.candidates[best]


def mine_hard_negatives(examples: Sequence[RetrievalExample], seed: int = 0) -> list[str | None]:
    rng = random.Random(seed)
    return [bm25_hard_negative(ex, rng) for ex in examples]
