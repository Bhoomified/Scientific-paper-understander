

from papertrace.roles.dataset import LABELS
from papertrace.roles.train import train


def _cfg(root, **model):
    return {
        "mode": "tiny", "seed": 0,
        "data": {"train": str(root / "train.jsonl"), "dev": str(root / "dev.jsonl"), "test": str(root / "test.jsonl")},
        "model": {"use_context": True, "embed_dim": 16, "encoder_hidden": 16, "context_hidden": 16, "dropout": 0.0,
                  "max_sentence_tokens": 16, "min_freq": 1, **model},
        "train": {"epochs": 3, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01, "warmup_ratio": 0.1,
                  "patience": 5},
    }


def test_train_reproducible_and_learns(tiny_csabstruct, tmp_path):
    cfg = _cfg(tiny_csabstruct)
    r1 = train(cfg, output_dir=tmp_path / "ck")
    r2 = train(cfg, output_dir=tmp_path / "ck2")
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert r1["history"][-1]["train_loss"] < r1["history"][0]["train_loss"]
    assert set(r1["test"]["per_class"]) == set(LABELS)
