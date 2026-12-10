import json

from experiments import m2_qasper_eval
from papertrace.common.io import read_csv
from papertrace.retrieval.role_prior import RolePrior
from papertrace.retrieval.train import train as train_m2
from papertrace.roles.train import train as train_m1


def test_qasper_eval_reports_recall_and_bootstrap(tiny_csabstruct, tiny_scitldr, tmp_path, monkeypatch):
    train_m1({"mode": "tiny", "seed": 0,
              "data": {"train": str(tiny_csabstruct / "train.jsonl"), "dev": str(tiny_csabstruct / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "context_hidden": 8, "max_sentence_tokens": 16,
                        "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01}}, output_dir=tmp_path / "m1")
    train_m2({"mode": "tiny", "seed": 0,
              "data": {"source": "scitldr", "train": str(tiny_scitldr / "train.jsonl"),
                       "dev": str(tiny_scitldr / "dev.jsonl")},
              "model": {"embed_dim": 8, "encoder_hidden": 8, "max_tokens": 32, "min_freq": 1},
              "train": {"epochs": 1, "batch_size": 4, "lr": 0.01, "tau": 0.05}}, output_dir=tmp_path / "m2")
    RolePrior({"setup": {"background": 0.1, "objective": 0.1, "method": 0.6, "result": 0.1, "other": 0.1}},
              lam=1.0).save(tmp_path / "m2" / "role_prior.json")
    paper = {"title": "T", "abstract": "A", "full_text": [
        {"section_name": "Intro", "paragraphs": ["We study claim verification.", "The dataset has 5k documents."]},
        {"section_name": "Results", "paragraphs": ["Our model wins by 3 points."]}],
        "qas": [{"question": "What dataset is used?", "question_id": "q1", "answers": [
            {"answer": {"unanswerable": False, "evidence": ["The dataset has 5k documents."]}}]}]}
    (tmp_path / "q.json").write_text(json.dumps({"paper1": paper}))
    monkeypatch.setattr(m2_qasper_eval, "results_dir", lambda: tmp_path)
    assert m2_qasper_eval.main(["--m2", str(tmp_path / "m2"), "--m1", str(tmp_path / "m1"),
                                "--qasper-test", str(tmp_path / "q.json"), "--name", "t"]) == 0
    rows = read_csv(tmp_path / "m2_qasper_t.csv")
    assert [r["model"] for r in rows] == ["bm25", "dense", "dense+role_prior"]
    assert all(float(r["recall@10"]) == 1.0 for r in rows)  # three candidates: always within the top 10
    boot = read_csv(tmp_path / "m2_qasper_t_bootstrap.csv")[0]
    assert float(boot["mean_diff"]) == 0.0 and float(boot["lambda"]) == 1.0
