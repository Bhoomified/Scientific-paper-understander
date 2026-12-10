import json

import pytest

from papertrace.common.io import DataFormatError
from papertrace.retrieval.dataset import infer_field, load_qasper, load_scitldr_proxy, positive_texts


def test_scitldr_proxy(tiny_scitldr, tmp_path):
    ex = load_scitldr_proxy(tiny_scitldr / "dev.jsonl")
    assert len(ex) == 4 and ex[0].positives == {"S1"} and ex[0].field == "tldr"
    assert "TraceNet" in positive_texts(ex)[0]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"paper_id": "x", "source": ["a"], "source_labels": [1, 0], "target": ["t"]}) + "\n")
    with pytest.raises(DataFormatError):
        load_scitldr_proxy(bad)


def test_qasper_loader(tmp_path):
    paper = {"title": "T", "abstract": "A", "full_text": [
        {"section_name": "Intro", "paragraphs": ["We study X.", "", "The dataset has 5k documents."]},
        {"section_name": "Results", "paragraphs": ["Our model wins by 3 points."]}],
        "qas": [{"question": "What dataset is used?", "question_id": "q1", "answers": [
            {"answer": {"unanswerable": False, "evidence": ["The dataset has 5k documents.", "FLOAT SELECTED: Table 1"]}}]},
            {"question": "Unanswerable?", "question_id": "q2", "answers": [{"answer": {"unanswerable": True, "evidence": []}}]}]}
    (tmp_path / "q.json").write_text(json.dumps({"paper1": paper}))
    ex = load_qasper(tmp_path / "q.json")
    assert len(ex) == 1 and ex[0].positives == {"P2"} and ex[0].field == "setup"
    assert ex[0].cand_ids == ["P1", "P2", "P3"]


def test_infer_field():
    assert infer_field("What are the limitations of the approach?") == "stated_limitations"
    assert infer_field("How well does the model perform?") == "results"
    assert infer_field("Which datasets are used?") == "setup"
    assert infer_field("What architecture do they use?") == "method"
    assert infer_field("Hello there") is None
