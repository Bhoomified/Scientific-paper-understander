from papertrace.common.schema import Paragraph
from papertrace.roles.predict import RolePredictor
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


def test_predictor_averages_sentence_roles(tiny_csabstruct, tmp_path):
    train(_cfg(tiny_csabstruct), output_dir=tmp_path / "ck")
    pred = RolePredictor.load(tmp_path / "ck")
    paras = [Paragraph(id="P1", text="We train a bidirectional LSTM encoder with dropout. Code is available online."),
             Paragraph(id="P2", text="Results show large gains over the baseline.")]
    out = pred.predict(paras)
    assert all(abs(sum(p.role_probs.values()) - 1) < 1e-5 for p in out)
    assert out[0].id == "P1" and paras[0].role_probs is None
