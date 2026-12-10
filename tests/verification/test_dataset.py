import json

from papertrace.verification.dataset import (
    build_scitldr_examples,
    build_split,
    load_scifact,
    names_from_scitldr,
)


def test_scitldr_examples(tiny_scitldr):
    names = names_from_scitldr(tiny_scitldr / "train.jsonl")
    assert "TraceNet" in names and "QASPER" in names
    ex = build_scitldr_examples(tiny_scitldr / "test.jsonl", names, seed=0)
    pos = [e for e in ex if e.label == 1]
    assert len(pos) == 4 and all(e.error_type == "none" for e in pos)
    types = {e.error_type for e in ex if e.label == 0}
    assert {"unrelated", "negation"} <= types
    unrelated = [e for e in ex if e.error_type == "unrelated"]
    assert all(e.claim not in e.evidence for e in unrelated)
    assert build_scitldr_examples(tiny_scitldr / "test.jsonl", names, seed=0) == ex  # deterministic


def test_build_split(tiny_scitldr):
    cfg = {"sources": ["scitldr"], "scitldr": {s: str(tiny_scitldr / f"{s}.jsonl") for s in ("train", "dev", "test")}}
    assert len(build_split(cfg, "dev")) > 4


def test_scifact_loader(tmp_path):
    corpus = [{"doc_id": 1, "title": "t", "abstract": ["Drug A lowers risk.", "It was safe."]},
              {"doc_id": 2, "title": "u", "abstract": ["Unrelated finding."]}]
    claims = [{"id": 1, "claim": "Drug A lowers risk.", "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]},
               "cited_doc_ids": [1]},
              {"id": 2, "claim": "Drug A raises risk.", "evidence": {"1": [{"sentences": [0], "label": "CONTRADICT"}]},
               "cited_doc_ids": [1]},
              {"id": 3, "claim": "Something else.", "evidence": {}, "cited_doc_ids": [2]}]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(c) for c in corpus))
    (tmp_path / "claims.jsonl").write_text("\n".join(json.dumps(c) for c in claims))
    ex = load_scifact(tmp_path / "claims.jsonl", tmp_path / "corpus.jsonl")
    assert [(e.label, e.error_type) for e in ex] == [(1, "none"), (0, "contradict"), (0, "no_evidence")]
    assert ex[0].evidence == "Drug A lowers risk."


def test_scifact_train_dev_split_by_id(tmp_path):
    corpus = [{"doc_id": 1, "title": "t", "abstract": ["Drug A lowers risk."]}]
    claims = [{"id": i, "claim": f"Claim {i}.", "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]},
               "cited_doc_ids": [1]} for i in (10, 11, 12, 20)]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(c) for c in corpus))
    (tmp_path / "claims.jsonl").write_text("\n".join(json.dumps(c) for c in claims))
    dev = load_scifact(tmp_path / "claims.jsonl", tmp_path / "corpus.jsonl", part="dev")
    train = load_scifact(tmp_path / "claims.jsonl", tmp_path / "corpus.jsonl", part="train")
    assert [e.claim for e in dev] == ["Claim 10.", "Claim 20."] and [e.claim for e in train] == ["Claim 11.", "Claim 12."]
