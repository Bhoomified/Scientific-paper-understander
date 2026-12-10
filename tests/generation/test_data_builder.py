import json

from papertrace.generation.data_builder import qa_examples, silver_examples, tldr_examples


def test_tldr_examples(tiny_scitldr):
    rows = tldr_examples(tiny_scitldr / "dev.jsonl")
    assert len(rows) == 4 and rows[0]["task"] == "tldr"
    assert json.loads(rows[0]["target"])["tldr"].startswith("TraceNet")
    assert "[P1]" in rows[0]["prompt"]


def test_qa_examples_cite_evidence(tmp_path):
    paper = {"title": "T", "full_text": [{"section_name": "S", "paragraphs": [
        "We study verification.", "The dataset has 5k documents.", "Results improve by 3 points.", "Other text."]}],
        "qas": [{"question": "What dataset?", "question_id": "q", "answers": [{"answer": {
            "unanswerable": False, "free_form_answer": "", "extractive_spans": ["5k documents"],
            "yes_no": None, "evidence": ["The dataset has 5k documents."]}}]}]}
    (tmp_path / "q.json").write_text(json.dumps({"p": paper}))
    rows = qa_examples(tmp_path / "q.json", n_distractors=2)
    assert len(rows) == 1
    target = json.loads(rows[0]["target"])
    assert target["answer"] == "5k documents" and len(target["cites"]) == 1
    cited = target["cites"][0]
    assert f"[{cited}] (S) The dataset has 5k documents." in rows[0]["prompt"]


def test_silver_missing_is_empty(tmp_path):
    assert silver_examples(tmp_path / "none.jsonl") == []
