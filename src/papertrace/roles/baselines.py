"""M1 baselines: majority class and sentence-only TF-IDF + logistic regression."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from papertrace.roles.dataset import Document


def _flatten(docs: Sequence[Document]) -> tuple[list[str], list[int]]:
    sents, labels = [], []
    for d in docs:
        sents.extend(d.sentences)
        labels.extend(d.labels or [])
    return sents, labels


class MajorityBaseline:
    def fit(self, docs: Sequence[Document]) -> MajorityBaseline:
        _, labels = _flatten(docs)
        self.label_ = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, docs: Sequence[Document]) -> list[int]:
        return [self.label_ for d in docs for _ in d.sentences]


class TfidfLogRegBaseline:
    """Each sentence is classified on its own (no document context)."""

    def __init__(self, seed: int = 0):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000, random_state=seed)

    def fit(self, docs: Sequence[Document]) -> TfidfLogRegBaseline:
        sents, labels = _flatten(docs)
        self.clf.fit(self.vec.fit_transform(sents), labels)
        return self

    def predict_proba(self, sentences: Sequence[str]) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform(list(sentences)))

    def predict(self, docs: Sequence[Document]) -> list[int]:
        sents, _ = _flatten(docs)
        return [int(self.clf.classes_[i]) for i in self.predict_proba(sents).argmax(1)]
