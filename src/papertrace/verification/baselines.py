"""M4 baselines with the Verifier interface: lexical overlap, TF-IDF pair features + LR, MiniCheck."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from papertrace.common.text import content_words, find_numbers
from papertrace.verification.calibrate import calibrate_threshold

_NEG = {"not", "no", "never", "cannot", "fails", "without", "neither", "nor"}


def overlap_score(claim: str, evidence: str) -> float:
    """Fraction of the claim's content words (and numbers) that appear in the evidence."""
    cw = content_words(claim)
    if not cw:
        return 0.0
    ev = set(content_words(evidence))
    return sum(w in ev for w in cw) / len(cw)


class _ThresholdMixin:
    threshold = 0.5

    def score(self, claim: str, evidence_texts: Sequence[str]) -> float:
        texts = [t for t in evidence_texts if t and t.strip()]
        return float(self.score_pairs([claim], [" ".join(texts)])[0]) if texts else 0.0

    def is_supported(self, score: float) -> bool:
        return score >= self.threshold

    def calibrate(self, claims, evidences, labels) -> float:
        self.threshold, _ = calibrate_threshold(labels, self.score_pairs(claims, evidences))
        return self.threshold


class LexicalOverlapVerifier(_ThresholdMixin):
    name = "lexical"

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def score_pairs(self, claims: Sequence[str], evidences: Sequence[str]) -> list[float]:
        return [overlap_score(c, e) for c, e in zip(claims, evidences, strict=True)]


def _pair_features(claim: str, evidence: str) -> list[float]:
    cn, en = set(find_numbers(claim)), set(find_numbers(evidence))
    cneg = len(_NEG & set(claim.lower().split()))
    eneg = len(_NEG & set(evidence.lower().split()))
    return [overlap_score(claim, evidence), float(len(cn - en)), float(len(cn) > 0), float(cneg != eneg),
            float(cneg > eneg)]


class TfidfPairVerifier(_ThresholdMixin):
    """Features: elementwise product and |difference| of claim/evidence TF-IDF vectors, their cosine,
    plus overlap, unmatched-number and negation-mismatch indicators, fed to logistic regression."""

    name = "tfidf_lr"

    def __init__(self, seed: int = 0):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
        self.clf = LogisticRegression(max_iter=3000, random_state=seed)

    def _features(self, claims, evidences):
        c = self.vec.transform(list(claims))
        e = self.vec.transform(list(evidences))
        cos = np.asarray(c.multiply(e).sum(1))
        dense = np.array([_pair_features(a, b) for a, b in zip(claims, evidences, strict=True)])
        return sp.hstack([c.multiply(e), abs(c - e), sp.csr_matrix(cos), sp.csr_matrix(dense)]).tocsr()

    def fit(self, claims, evidences, labels) -> TfidfPairVerifier:
        self.vec.fit(list(claims) + list(evidences))
        self.clf.fit(self._features(claims, evidences), list(labels))
        return self

    def score_pairs(self, claims, evidences) -> list[float]:
        return self.clf.predict_proba(self._features(claims, evidences))[:, 1].tolist()


class MiniCheckVerifier(_ThresholdMixin):  # pragma: no cover - optional dependency, full mode only
    """Wrapper around MiniCheck (Tang et al., 2024) when the ``minicheck`` package is installed."""

    name = "minicheck"

    def __init__(self, model_name: str = "flan-t5-large", threshold: float = 0.5):
        try:
            from minicheck.minicheck import MiniCheck
        except ImportError as exc:
            raise ImportError("MiniCheck baseline needs `pip install minicheck` "
                              "(see github.com/Liyan06/MiniCheck)") from exc
        self.model = MiniCheck(model_name=model_name)
        self.threshold = threshold

    def score_pairs(self, claims, evidences) -> list[float]:
        _, probs, _, _ = self.model.score(docs=list(evidences), claims=list(claims))
        return [float(p) for p in probs]
