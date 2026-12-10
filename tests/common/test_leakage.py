import json

from papertrace.common import leakage as L


def test_keys_and_exclusion(tmp_path, monkeypatch):
    row = {"paper_id": "abc", "title": "A  Great Paper!"}
    assert L.scitldr_keys(row) == {"openreview:abc", "title:a great paper"}
    assert L.text_key("claim", "Drug A works.") == L.text_key("claim", "drug a works")
    path = tmp_path / "ex.json"
    path.write_text(json.dumps({"exclude": ["openreview:abc"]}))
    monkeypatch.setenv("PAPERTRACE_EXCLUSIONS", str(path))
    assert L.is_excluded(L.scitldr_keys(row), "train")
    assert not L.is_excluded(L.scitldr_keys(row), "test")
    assert not L.is_excluded({"openreview:zzz"}, "dev")
    monkeypatch.setenv("PAPERTRACE_EXCLUSIONS", str(tmp_path / "missing.json"))
    assert not L.is_excluded(L.scitldr_keys(row), "train")


def test_split_from_path():
    assert L.split_from_path("data/csabstruct/test.jsonl") == "test"
    assert L.split_from_path("qasper-dev-v0.3.json") == "dev"
    assert L.split_from_path("claims_train_1.jsonl") == "train"
    assert L.split_from_path("weird.jsonl") == "train"
