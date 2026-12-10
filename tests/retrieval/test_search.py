
import numpy as np
import pytest

from papertrace.common.schema import Paragraph
from papertrace.retrieval.baselines import BM25Scorer, TfidfScorer
from papertrace.retrieval.role_prior import RolePrior
from papertrace.retrieval.search import DenseScorer, Retriever, load_retriever
from papertrace.retrieval.train import train


def _cfg(root):
    return {"mode": "tiny", "seed": 0,
            "data": {"source": "scitldr", "train": str(root / "train.jsonl"), "dev": str(root / "dev.jsonl")},
            "model": {"embed_dim": 16, "encoder_hidden": 16, "dropout": 0.0, "max_tokens": 32, "min_freq": 1},
            "train": {"epochs": 3, "batch_size": 4, "lr": 0.01, "tau": 0.05, "patience": 5, "warmup_ratio": 0.1}}


def test_retriever_lambda_zero_matches_plain_and_prior_reranks():
    paras = [Paragraph(id="P1", text="we propose a model", role_probs={"method": 0.9, "result": 0.1}),
             Paragraph(id="P2", text="the model improves accuracy", role_probs={"method": 0.1, "result": 0.9})]
    prior = RolePrior({"results": {"background": 0.05, "objective": 0.05, "method": 0.05, "result": 0.8, "other": 0.05}})
    plain = Retriever(BM25Scorer()).search("model", paras, field="results")
    zero = Retriever(BM25Scorer(), prior, lam=0.0).search("model", paras, field="results")
    assert plain == zero
    boosted = Retriever(BM25Scorer(), prior, lam=5.0).search("model", paras, field="results", k=1)
    assert boosted[0][0] == "P2"
    assert Retriever(TfidfScorer()).search("accuracy", paras)[0][0] == "P2"
    assert Retriever(BM25Scorer()).search("x", []) == []


def test_train_then_dense_search(tiny_scitldr, tmp_path):
    res = train(_cfg(tiny_scitldr), output_dir=tmp_path / "m2")
    assert res["history"][-1]["train_loss"] < res["history"][0]["train_loss"]
    retr = load_retriever({"backend": "dense", "checkpoint": str(tmp_path / "m2")})
    paras = [Paragraph(id=f"P{i}", text=t) for i, t in enumerate(["alpha beta", "verifies generated claims", "gamma"])]
    hits = retr.search("TraceNet verifies generated claims", paras, k=2)
    assert len(hits) == 2 and all(isinstance(s, float) for _, s in hits)
    scorer = retr.scorer
    assert isinstance(scorer, DenseScorer)
    np.testing.assert_allclose(scorer.embed(["gamma"]), scorer.embed(["gamma"]))  # cache hit is stable
    scorer.cache_size = 2  # more texts than the cache holds: no vector of this call may be evicted early
    many = [f"text number {i}" for i in range(5)] + ["gamma", "text number 0"]
    assert scorer.embed(many).shape == (7, scorer.model.out_dim) and len(scorer.cache) == 2
    out = scorer.embed(many)
    np.testing.assert_allclose(out[0], out[-1], atol=1e-6)
    with pytest.raises(ValueError):
        load_retriever({"backend": "faiss"})
