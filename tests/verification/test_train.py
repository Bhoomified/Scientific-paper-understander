from papertrace.verification.model import Verifier
from papertrace.verification.train import train, verification_report


def _cfg(root):
    return {"mode": "tiny", "seed": 0,
            "data": {"sources": ["scitldr"], "scitldr": {s: str(root / f"{s}.jsonl") for s in ("train", "dev", "test")}},
            "model": {"d_model": 16, "n_heads": 2, "n_layers": 1, "ff_dim": 32, "dropout": 0.0, "max_length": 64,
                      "min_freq": 1},
            "train": {"epochs": 3, "batch_size": 8, "lr": 3e-3, "patience": 5}}


def test_train_calibrate_save_load(tiny_scitldr, tmp_path):
    r1 = train(_cfg(tiny_scitldr), output_dir=tmp_path / "m4")
    r2 = train(_cfg(tiny_scitldr), output_dir=tmp_path / "m4b")
    assert [h["train_loss"] for h in r1["history"]] == [h["train_loss"] for h in r2["history"]]
    assert "negation" in r1["test"]["per_type_accuracy"]
    v = Verifier.load(tmp_path / "m4")
    assert v.threshold == r1["threshold"]
    assert 0.0 <= v.score("TraceNet verifies claims.", ["We propose TraceNet."]) <= 1.0


def test_verification_report_per_type():
    from papertrace.verification.dataset import VerificationExample as E

    ex = [E("a", "b", 1), E("c", "d", 0, "negation"), E("e", "f", 0, "number")]
    rep = verification_report(ex, [0.9, 0.2, 0.8], threshold=0.5)
    assert rep["per_type_accuracy"] == {"negation": 1.0, "none": 1.0, "number": 0.0}
    assert rep["balanced_accuracy"] == 0.75
