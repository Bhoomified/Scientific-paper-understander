"""Evaluation metrics implemented from first principles (classification, ranking, ROUGE)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> np.ndarray:
    """Rows are gold labels, columns are predictions."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        cm[int(t), int(p)] += 1
    return cm


def per_class_prf(cm: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.diag(cm).astype(float)
    pred = cm.sum(axis=0).astype(float)
    gold = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    recall = np.divide(tp, gold, out=np.zeros_like(tp), where=gold > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"precision": precision, "recall": recall, "f1": f1, "support": gold}


def classification_report(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str]) -> dict:
    """Micro/macro F1, accuracy, per-class P/R/F1 and the confusion matrix."""
    n = len(labels)
    cm = confusion_matrix(y_true, y_pred, n)
    prf = per_class_prf(cm)
    total = cm.sum()
    accuracy = float(np.trace(cm) / total) if total else 0.0
    # Micro-F1 equals accuracy for single-label multi-class classification.
    present = prf["support"] > 0
    macro_f1 = float(prf["f1"][present].mean()) if present.any() else 0.0
    return {
        "accuracy": accuracy,
        "micro_f1": accuracy,
        "macro_f1": macro_f1,
        "per_class": {
            lab: {k: float(prf[k][i]) for k in ("precision", "recall", "f1", "support")}
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def binary_f1(y_true: Sequence[int], y_pred: Sequence[int], positive: int = 1) -> float:
    yt = np.asarray(y_true) == positive
    yp = np.asarray(y_pred) == positive
    tp = float(np.sum(yt & yp))
    fp = float(np.sum(~yt & yp))
    fn = float(np.sum(yt & ~yp))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def balanced_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Mean of per-class recall over the classes present in ``y_true``."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    recalls = [float(np.mean(yp[yt == c] == c)) for c in np.unique(yt)]
    return float(np.mean(recalls)) if recalls else 0.0


def auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get half credit)."""
    yt = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(yt.sum())
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    u = ranks[yt == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def rank_of_first_relevant(ranked_ids: Sequence, relevant: set) -> int | None:
    """1-based rank of the first relevant item, or None when none is retrieved."""
    for i, pid in enumerate(ranked_ids, start=1):
        if pid in relevant:
            return i
    return None


def recall_at_k(ranked_ids: Sequence, relevant: set, k: int) -> float:
    """Fraction of relevant items that appear in the top ``k``."""
    if not relevant:
        return 0.0
    return len(set(list(ranked_ids)[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank(ranked_ids: Sequence, relevant: set) -> float:
    r = rank_of_first_relevant(ranked_ids, relevant)
    return 0.0 if r is None else 1.0 / r


def retrieval_report(rankings: Sequence[Sequence], relevants: Sequence[set], ks=(1, 3, 5, 10)) -> dict:
    """Mean Recall@k and MRR over queries."""
    out = {f"recall@{k}": float(np.mean([recall_at_k(r, g, k) for r, g in zip(rankings, relevants, strict=True)]))
           for k in ks}
    out["mrr"] = float(np.mean([reciprocal_rank(r, g) for r, g in zip(rankings, relevants, strict=True)]))
    out["n_queries"] = len(rankings)
    return out


_ROUGE_SCORER = None


def _rouge_scorer():
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        from rouge_score import rouge_scorer

        _ROUGE_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    return _ROUGE_SCORER


def rouge_multi_ref(prediction: str, references: Sequence[str]) -> dict:
    """ROUGE-1/2/L F1 against several references, both max-over-refs and mean-over-refs."""
    if not references:
        raise ValueError("at least one reference is required")
    scorer = _rouge_scorer()
    per_ref = [scorer.score(ref, prediction) for ref in references]
    out = {}
    for key in ("rouge1", "rouge2", "rougeL"):
        vals = [s[key].fmeasure for s in per_ref]
        out[f"{key}_max"] = float(max(vals))
        out[f"{key}_mean"] = float(np.mean(vals))
    return out
