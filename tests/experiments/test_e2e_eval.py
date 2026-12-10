import pytest

from experiments import e2e_eval
from papertrace.common.io import read_csv, write_csv
from papertrace.pipeline.orchestrator import Components
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from papertrace.verification.baselines import LexicalOverlapVerifier
from tests.pipeline.test_orchestrator import StubGenerator


def test_condition_config_maps_choices_and_overrides():
    cfg = e2e_eval.condition_config("A2", "configs/pipeline.yaml", ["retriever.k=7"])
    assert cfg["generator"]["active"] == "fine_tuned" and cfg["verifier"]["backend"] == "m4"
    assert cfg["rewrite"]["enabled"] is False and cfg["retriever"]["k"] == 7
    assert e2e_eval.condition_config("E0", "configs/pipeline.yaml")["verifier"]["backend"] == "off"
    with pytest.raises(ValueError):
        e2e_eval.condition_config("E9", "configs/pipeline.yaml")


def test_cards_writes_annotation_sheet(sample_pdf, tmp_path, monkeypatch):
    comps = Components(Retriever(BM25Scorer()), StubGenerator(), None, LexicalOverlapVerifier(0.7))
    monkeypatch.setattr(e2e_eval, "get_components", lambda cfg: comps)
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "paper1.pdf").write_bytes(sample_pdf.read_bytes())
    sheet = e2e_eval.run_cards(pdf_dir, "E1", "configs/pipeline.yaml", [], tmp_path / "out")
    rows = read_csv(sheet)
    assert rows[0]["field"] == "tldr"
    statuses = {r["status"] for r in rows}
    assert {"supported", "withheld"} <= statuses
    assert all(r["supported"] == "" for r in rows)
    assert (tmp_path / "out" / "E1" / "cards" / "paper1.json").exists()


def _row(cond, paper, idx, supported, annotator="a", displayed=True):
    return {"paper": paper, "condition": cond, "field": "results", "claim_index": idx, "claim": "c", "cites": "P1",
            "status": "supported", "displayed": displayed, "verifier_score": 0.9, "supported": supported,
            "annotator": annotator}


def test_score_rates_wilcoxon_and_kappa(tmp_path):
    rows = []
    # E2: paper rates 1.0, 1.0, 0.5 ; E1: 0.5, 0.0, 0.5 (hand-computed)
    for paper, labels in {"p1": [1, 1], "p2": [1, 1], "p3": [1, 0]}.items():
        rows += [_row("E2", paper, i, v) for i, v in enumerate(labels)]
    for paper, labels in {"p1": [1, 0], "p2": [0, 0], "p3": [0, 1]}.items():
        rows += [_row("E1", paper, i, v) for i, v in enumerate(labels)]
    rows.append(_row("E1", "p1", 9, 1, displayed=False))  # withheld claims do not count
    rows += [_row("E2", "p1", 0, 1, annotator="b"), _row("E2", "p3", 1, 1, annotator="b")]  # second annotator
    write_csv(tmp_path / "s.csv", rows, fieldnames=e2e_eval.SHEET_COLUMNS)
    res = e2e_eval.score([str(tmp_path / "s.csv")], ["E2:E1"], tmp_path)
    rate = {r["condition"]: r["supported_claim_rate"] for r in res["summary"]}
    assert rate["E2"] == pytest.approx(2.5 / 3) and rate["E1"] == pytest.approx(1 / 3)
    assert {r["condition"]: r["claims_per_paper"] for r in res["summary"]}["E1"] == pytest.approx(2.0)
    assert res["tests"][0]["papers"] == 3
    assert res["kappa"] is not None
    assert (tmp_path / "e2e_eval_summary.csv").exists()


def test_full_pipeline_config_points_at_full_checkpoints():
    cfg = e2e_eval.condition_config("E2", "configs/pipeline_full.yaml")
    assert cfg["verifier"]["checkpoint"] == "checkpoints/m4_full"
    assert cfg["retriever"]["role_prior_path"] == "checkpoints/m2_full/role_prior.json"
    assert cfg["generator"]["active"] == "fine_tuned" and cfg["fields"]  # inherited from pipeline.yaml
