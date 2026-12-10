from papertrace.retrieval.fit_prior import fit
from papertrace.retrieval.role_prior import RolePrior
from papertrace.retrieval.search import load_retriever
from papertrace.retrieval.train import train as train_m2
from papertrace.roles.train import train as train_m1


def test_fit_prior_tunes_lambda_and_is_loaded(tiny_csabstruct, tiny_scitldr, tmp_path):
    m1_cfg = {"mode": "tiny", "seed": 0,
              "data": {"train": str(tiny_csabstruct / "train.jsonl"), "dev": str(tiny_csabstruct / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "context_hidden": 8, "max_sentence_tokens": 16,
                        "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01}}
    m2_cfg = {"mode": "tiny", "seed": 0,
              "data": {"source": "scitldr", "train": str(tiny_scitldr / "train.jsonl"), "dev": str(tiny_scitldr / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "max_tokens": 32, "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr": 0.01, "tau": 0.05},
              "role_prior": {"alpha": 1.0, "lambdas": [0.0, 1.0]}}
    train_m1(m1_cfg, output_dir=tmp_path / "m1")
    train_m2(m2_cfg, output_dir=tmp_path / "m2")
    res = fit(tmp_path / "m1", tmp_path / "m2", m2_cfg, qasper_train=None)
    assert [r["lambda"] for r in res["dev_rows"]] == [0.0, 1.0]
    assert res["best_lambda"] in (0.0, 1.0) and "tldr" in res["prior"].table
    res["prior"].save(tmp_path / "m2" / "role_prior.json")
    assert RolePrior.load(tmp_path / "m2" / "role_prior.json").lam == res["best_lambda"]
    retr = load_retriever({"backend": "bm25", "role_prior": True, "role_prior_path": str(tmp_path / "m2" / "role_prior.json"),
                           "lambda": 99.0})
    assert retr.lam == res["best_lambda"]  # the stored, dev-tuned value wins over the config default


def test_fit_prior_full_mode_tunes_lambda_on_qasper_dev(tiny_csabstruct, tiny_scitldr, tmp_path):
    import json

    m1_cfg = {"mode": "tiny", "seed": 0,
              "data": {"train": str(tiny_csabstruct / "train.jsonl"), "dev": str(tiny_csabstruct / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "context_hidden": 8, "max_sentence_tokens": 16,
                        "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01}}
    m2_cfg = {"mode": "tiny", "seed": 0,
              "data": {"source": "scitldr", "train": str(tiny_scitldr / "train.jsonl"), "dev": str(tiny_scitldr / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "max_tokens": 32, "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr": 0.01, "tau": 0.05}}
    train_m1(m1_cfg, output_dir=tmp_path / "m1")
    train_m2(m2_cfg, output_dir=tmp_path / "m2")
    paper = {"title": "T", "abstract": "A", "full_text": [
        {"section_name": "Experiments", "paragraphs": ["We evaluate on the QASPER dataset with 5k documents.",
                                                        "Our model improves Recall@10 by 7 points."]}],
        "qas": [{"question": "What dataset do they use?", "question_id": "q1", "answers": [
            {"answer": {"unanswerable": False, "evidence": ["We evaluate on the QASPER dataset with 5k documents."]}}]}]}
    for split in ("train", "dev"):
        (tmp_path / f"q-{split}.json").write_text(json.dumps({f"{split}1": paper}))
    full_cfg = {**m2_cfg, "data": {"source": "qasper", "train": str(tmp_path / "q-train.json"),
                                   "dev": str(tmp_path / "q-dev.json")},
                "role_prior": {"lambdas": [0.0, 2.0], "scitldr_train": str(tiny_scitldr / "train.jsonl")}}
    res = fit(tmp_path / "m1", tmp_path / "m2", full_cfg)
    assert [r["lambda"] for r in res["dev_rows"]] == [0.0, 2.0] and 0 <= res["dev_rows"][0]["mrr"] <= 1
    assert {"tldr", "setup"} <= set(res["prior"].table)
