

from papertrace.retrieval.train import train


def _cfg(root):
    return {"mode": "tiny", "seed": 0,
            "data": {"source": "scitldr", "train": str(root / "train.jsonl"), "dev": str(root / "dev.jsonl")},
            "model": {"embed_dim": 16, "encoder_hidden": 16, "dropout": 0.0, "max_tokens": 32, "min_freq": 1},
            "train": {"epochs": 3, "batch_size": 4, "lr": 0.01, "tau": 0.05, "patience": 5, "warmup_ratio": 0.1}}


def test_train_reproducible(tiny_scitldr, tmp_path):
    r1 = train(_cfg(tiny_scitldr), output_dir=tmp_path / "a")
    r2 = train(_cfg(tiny_scitldr), output_dir=tmp_path / "b")
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert r1["history"][-1]["train_loss"] < r1["history"][0]["train_loss"]
    assert 0.0 <= r1["best_dev_mrr"] <= 1.0
