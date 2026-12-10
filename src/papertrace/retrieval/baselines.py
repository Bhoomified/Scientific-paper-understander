"""Lexical retrieval baselines with the same ``score(query, texts)`` interface as the dense scorer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from papertrace.retrieval.negatives import bm25_scores


class BM25Scorer:
    name = "bm25"

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(bm25_scores(query, texts), dtype=float)


class TfidfScorer:
    """TF-IDF cosine; the vocabulary is fitted on the paper's own passages (plus the query)."""

    name = "tfidf"

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        try:
            m = vec.fit_transform(list(texts) + [query])
        except ValueError:  # empty vocabulary (e.g. only stopwords)
            return np.zeros(len(texts))
        return (m[:-1] @ m[-1].T).toarray().ravel()
