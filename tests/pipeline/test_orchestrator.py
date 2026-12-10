import json

import pytest

from papertrace.common.config import load_config
from papertrace.generation.backends import Generator
from papertrace.pipeline.orchestrator import (
    ComponentError,
    Components,
    apply_choices,
    ask,
    build_components,
    explain,
)
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from papertrace.verification.baselines import LexicalOverlapVerifier


class StubGenerator(Generator):
    """Card with a supported claim, an unsupported one (rewritten), a hopeless one and a bad citation."""

    name = "stub"
    label = "stub generator"

    def __init__(self, card_outputs=None):
        self.calls = []
        self.card_outputs = list(card_outputs or [])

    def generate(self, prompt):
        self.calls.append(prompt.task)
        if prompt.task == "card":
            if self.card_outputs:
                return self.card_outputs.pop(0)
            return json.dumps({"tldr": "TraceNet links every generated claim to the paragraphs that support it.", "fields": {
                "method": [{"claim": "TraceNet encodes each paragraph with a bidirectional LSTM", "cites": ["P4"]}],
                "results": [{"claim": "TraceNet doubles accuracy on ImageNet", "cites": ["P6", "P99"]}],
                "stated_limitations": [{"claim": "It solves every task perfectly", "cites": []}],
            }})
        if prompt.task == "rewrite":
            if "ImageNet" in prompt.meta["original"]:
                return '{"claim": "TraceNet improves Recall@10 from 61.2 to 68.4 on QASPER", "cites": ["P6"]}'
            return '{"claim": "Still unsupported nonsense", "cites": []}'
        if prompt.task == "qa":
            return '{"answer": "The verifier reaches a balanced accuracy of 81.5 percent", "cites": ["P6"]}'
        raise AssertionError(prompt.task)


@pytest.fixture()
def comps():
    return Components(Retriever(BM25Scorer()), StubGenerator(), None, LexicalOverlapVerifier(0.7))


@pytest.fixture()
def cfg():
    return load_config("configs/pipeline.yaml")


def test_explain_verifies_rewrites_and_withholds(sample_pdf, comps, cfg):
    card = explain(sample_pdf, cfg, components=comps)
    method = card.fields["method"][0]
    assert method.status == "supported" and method.verified and method.cites == ["P4"]
    res = card.fields["results"][0]
    assert res.status == "rewritten" and res.original_text.startswith("TraceNet doubles")
    assert [w.text for w in card.withheld] == ["Still unsupported nonsense"] and card.withheld[0].field == "stated_limitations"
    assert card.meta["invalid_cites"] == 1 and card.meta["rewrites"] == 2
    assert set(card.meta["latency_ms"]) >= {"parse", "roles", "retrieve", "generate", "verify", "total"}
    assert card.tldr_verified is True
    assert comps.generator.calls.count("card") == 1


def test_verifier_off_marks_unverified(sample_paragraphs, cfg):
    comps = Components(Retriever(BM25Scorer()), StubGenerator(), None, None)
    card = explain(sample_paragraphs, cfg, components=comps)
    assert all(c.status == "unverified" for cl in card.fields.values() for c in cl)
    assert card.withheld == [] and "rewrite" not in comps.generator.calls


def test_bad_json_is_regenerated_then_reported(sample_paragraphs, cfg):
    gen = StubGenerator(card_outputs=["not json", "still not json"])
    card = explain(sample_paragraphs, cfg, components=Components(Retriever(BM25Scorer()), gen, None, None))
    assert "generation failed" in card.meta["error"] and card.meta["generation_attempts"] == 2
    gen = StubGenerator(card_outputs=["oops", '{"tldr": "t", "fields": {}}'])
    card = explain(sample_paragraphs, cfg, components=Components(Retriever(BM25Scorer()), gen, None, None))
    assert card.tldr == "t" and "error" not in card.meta


def test_ask(sample_paragraphs, comps, cfg):
    ans = ask("What balanced accuracy does the verifier reach?", sample_paragraphs, cfg, components=comps)
    assert ans.cites == ["P6"] and ans.status == "supported"
    with pytest.raises(ValueError):
        ask("  ", sample_paragraphs, cfg, components=comps)


def test_apply_choices_and_missing_checkpoints(cfg, tmp_path):
    out = apply_choices(cfg, generator="extractive", retriever="bm25", role_prior=False, verifier="lexical")
    assert out["generator"]["active"] == "extractive" and out["retriever"]["backend"] == "bm25"
    assert cfg["retriever"]["backend"] == "dense"  # input not mutated
    with pytest.raises(ValueError):
        apply_choices(cfg, verifier="gpt")
    missing = apply_choices(cfg, generator="extractive")
    missing["roles"]["checkpoint"] = str(tmp_path / "nope")
    with pytest.raises(ComponentError, match="make train-tiny"):
        build_components(missing)


def test_build_components_with_baselines_only(cfg, sample_paragraphs, monkeypatch):
    monkeypatch.delenv("PAPERTRACE_LLM_BASE_URL", raising=False)
    c = apply_choices(cfg, generator="auto", retriever="bm25", role_prior=False, verifier="lexical")
    c["roles"]["enabled"] = False
    comps = build_components(c)
    assert comps.generator.name == "extractive" and any("extractive baseline" in n for n in comps.notes)
    card = explain(sample_paragraphs, c, components=comps)
    assert card.meta["components"]["generator_backend"] == "extractive"
    assert any(card.fields[f] for f in card.fields) or card.withheld
