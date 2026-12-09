import math

import pytest

from papertrace.common import metrics as M


def test_classification_report_hand_computed():
    rep = M.classification_report([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], ["a", "b", "c"])
    assert rep["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert rep["accuracy"] == pytest.approx(0.6)
    assert rep["micro_f1"] == pytest.approx(0.6)
    assert rep["per_class"]["a"]["f1"] == pytest.approx(0.5)
    assert rep["per_class"]["b"]["f1"] == pytest.approx(0.8)
    assert rep["per_class"]["c"]["f1"] == pytest.approx(0.0)
    assert rep["macro_f1"] == pytest.approx((0.5 + 0.8 + 0.0) / 3)


def test_binary_metrics():
    assert M.balanced_accuracy([1, 1, 1, 0], [1, 0, 1, 0]) == pytest.approx((2 / 3 + 1) / 2)
    # tp=2, fp=1, fn=1 -> 4/6
    assert M.binary_f1([1, 1, 1, 0], [1, 1, 0, 1]) == pytest.approx(4 / 6)
    assert M.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert M.auroc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert math.isnan(M.auroc([1, 1], [0.2, 0.3]))


def test_retrieval_metrics():
    ranked = ["a", "b", "c"]
    assert M.recall_at_k(ranked, {"b"}, 1) == 0.0
    assert M.recall_at_k(ranked, {"b"}, 2) == 1.0
    assert M.reciprocal_rank(ranked, {"b"}) == pytest.approx(0.5)
    assert M.reciprocal_rank(ranked, {"z"}) == 0.0
    rep = M.retrieval_report([ranked, ["c", "a"]], [{"b"}, {"c"}], ks=(1, 3))
    assert rep["recall@1"] == pytest.approx(0.5)
    assert rep["recall@3"] == pytest.approx(1.0)
    assert rep["mrr"] == pytest.approx(0.75)


def test_rouge_multi_ref():
    out = M.rouge_multi_ref("the cat sat", ["the cat sat", "a dog ran"])
    assert out["rouge1_max"] == pytest.approx(1.0)
    assert out["rouge1_mean"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        M.rouge_multi_ref("x", [])
