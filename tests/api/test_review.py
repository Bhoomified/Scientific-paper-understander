import json
import shutil

import pytest
from fastapi.testclient import TestClient

from papertrace.api import main as api
from papertrace.api.review import load_m1_review
from papertrace.common.config import PROJECT_ROOT
from papertrace.common.io import read_csv
from papertrace.pipeline import orchestrator as orch
from papertrace.roles.dataset import LABELS
from papertrace.roles.train import train

RESULTS = PROJECT_ROOT / "results"


def test_review_returns_the_csv_values():
    client = TestClient(api.app)
    r = client.get("/api/review/m1")
    assert r.status_code == 200
    body = r.json()
    assert body["available"]
    by_model = {s["model"]: s for s in body["summary"]}
    for row in read_csv(RESULTS / "m1_roles_summary.csv"):
        got = by_model[row["model"]]["metrics"]
        for metric in ("micro_f1", "macro_f1", "f1_objective"):
            assert got[metric]["mean"] == pytest.approx(float(row[f"{metric}_mean"]))
            assert got[metric]["std"] == pytest.approx(float(row[f"{metric}_std"]))
    stats = read_csv(RESULTS / "m1_model_stats.csv")
    assert {m["params"] for m in body["model_stats"]} == {int(s["params"]) for s in stats}
    cm = json.loads((RESULTS / "m1_confusion_tiny_context.json").read_text())
    assert next(c for c in body["confusion"] if c["variant"] == "tiny_context")["matrix"] == cm["matrix"]
    assert len(body["curves"]) == len(list((RESULTS / "curves").glob("m1_*.csv")))
    # Published results are micro-F1 on CSAbstruct, with their source.
    comparable = [p for p in body["published"] if p["comparable"]]
    assert comparable and all(p["metric"] == "micro-F1" and "1909.04054" in p["source"] for p in comparable)
    assert max(p["score"] for p in comparable) == 83.1
    others = [p for p in body["published"] if not p["comparable"]]
    assert all(p["note"] and "CSAbstruct" not in p["dataset"] for p in others)


def test_analysis_is_computed_from_the_numbers():
    review = load_m1_review()
    by = {s.model: s for s in review.summary}
    a = review.analysis
    assert a.best_model == max(by, key=lambda m: by[m].metrics["macro_f1"].mean)
    expected_gain = by["tiny_context"].metrics["macro_f1"].mean - by["tiny_no_context"].metrics["macro_f1"].mean
    assert a.macro_gain_from_context == pytest.approx(expected_gain)
    best = by[a.best_model]
    f1s = {lab: best.metrics[f"f1_{lab}"].mean for lab in LABELS}
    assert a.hardest_class == min(f1s, key=f1s.get)
    assert a.gap_to_published_micro == pytest.approx(83.1 - 100 * best.metrics["micro_f1"].mean)


def test_missing_results_are_reported_not_invented(tmp_path):
    review = load_m1_review(results_dir=tmp_path / "results", configs_dir=tmp_path, data_dir=tmp_path,
                            checkpoint=tmp_path / "nope")
    assert not review.available and review.missing
    assert review.summary == [] and review.examples == [] and not review.checkpoint_available
    assert review.analysis.best_model is None


def test_official_counts_and_examples_come_from_the_data_files(tmp_path, tiny_csabstruct):
    results = tmp_path / "results"
    shutil.copytree(RESULTS, results, ignore=shutil.ignore_patterns("raw", "e2e_cards", "figures"))
    review = load_m1_review(results_dir=results, data_dir=tiny_csabstruct, checkpoint=tmp_path / "nope")
    test_split = next(s for s in review.splits if s.split == "test")
    assert test_split.official_abstracts == 4
    assert review.examples and all(len(set(e.labels)) >= 4 for e in review.examples)


@pytest.fixture(scope="module")
def m1_checkpoint(tiny_csabstruct, tmp_path_factory):
    out = tmp_path_factory.mktemp("m1ck")
    cfg = {
        "mode": "tiny", "seed": 0,
        "data": {"train": str(tiny_csabstruct / "train.jsonl"), "dev": str(tiny_csabstruct / "dev.jsonl"),
                 "test": None},
        "model": {"use_context": True, "embed_dim": 16, "encoder_hidden": 16, "context_hidden": 16, "dropout": 0.0,
                  "max_sentence_tokens": 16, "min_freq": 1},
        "train": {"epochs": 2, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01, "warmup_ratio": 0.1,
                  "patience": 5},
    }
    train(cfg, output_dir=out)
    return out


def _client_with_checkpoint(monkeypatch, path):
    cfg = orch.load_pipeline_config(api.CONFIG_PATH)
    cfg["roles"]["checkpoint"] = str(path)
    monkeypatch.setattr(orch, "load_pipeline_config", lambda p=None: json.loads(json.dumps(cfg)))
    api._ROLE_PREDICTORS.clear()
    return TestClient(api.app)


def test_roles_predict_returns_labels_and_probabilities(monkeypatch, m1_checkpoint):
    client = _client_with_checkpoint(monkeypatch, m1_checkpoint)
    r = client.post("/api/roles/predict", json={"sentences": ["Prior work studies parsing.", "We propose a model.",
                                                                 "It improves accuracy."]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["labels"] == LABELS and len(body["predictions"]) == 3
    for p in body["predictions"]:
        assert p["label"] in LABELS
        assert sum(p["probs"].values()) == pytest.approx(1.0, abs=1e-5)
        assert p["label"] == max(p["probs"], key=p["probs"].get)
    r = client.post("/roles/predict", json={"text": "We study parsing. Our model wins."})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_roles_predict_without_checkpoint_is_503(monkeypatch, tmp_path):
    client = _client_with_checkpoint(monkeypatch, tmp_path / "missing")
    r = client.post("/api/roles/predict", json={"sentences": ["We propose a model."]})
    assert r.status_code == 503 and "make train-tiny" in r.json()["detail"]


def test_roles_predict_validates_input(monkeypatch, m1_checkpoint):
    client = _client_with_checkpoint(monkeypatch, m1_checkpoint)
    assert client.post("/api/roles/predict", json={"sentences": []}).status_code == 422
    assert client.post("/api/roles/predict", json={"sentences": ["x"] * 41}).status_code == 422
    assert client.post("/api/roles/predict", json={"text": "   "}).status_code == 422
