from experiments import m4_compare
from papertrace.common.io import write_jsonl
from papertrace.verification.train import train
from tests.verification.test_train import _cfg


def test_compare_calibrates_on_dev_and_runs_mcnemar(tiny_scitldr, tmp_path, monkeypatch):
    cfg = _cfg(tiny_scitldr)
    train(cfg, output_dir=tmp_path / "m4")
    gen = tmp_path / "generated.jsonl"
    write_jsonl(gen, [{"claim": "TraceNet verifies claims", "evidence": "TraceNet verifies generated claims.", "label": 1},
                      {"claim": "TraceNet doubles accuracy", "evidence": "TraceNet verifies generated claims.", "label": 0}])
    monkeypatch.setattr(m4_compare, "load_config", lambda path: cfg)
    monkeypatch.setattr(m4_compare, "results_dir", lambda: tmp_path)
    assert m4_compare.main(["--config", "x", "--verifiers", str(tmp_path / "m4"), "lexical", "tfidf",
                            "--test-jsonl", str(gen), "--name", "t"]) == 0
    from papertrace.common.io import read_csv
    rows = read_csv(tmp_path / "m4_compare_t.csv")
    assert [r["verifier"] for r in rows] == [str(tmp_path / "m4"), "lexical", "tfidf"]
    assert all(r["n"] == "2" for r in rows)
    assert len(read_csv(tmp_path / "m4_compare_t_mcnemar.csv")) == 2
