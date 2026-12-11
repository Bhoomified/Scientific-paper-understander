import json

import pytest

from papertrace.common.config import load_config
from papertrace.common.schema import Claim, LevelResult
from papertrace.generation.backends import Generator
from papertrace.generation.extractive import ExtractiveGenerator
from papertrace.generation.profile import PRESETS
from papertrace.pipeline.cache import ResultCache, cache_key, paper_hash
from papertrace.pipeline.levels import (
    STAGES,
    LevelUnavailable,
    explain_level,
    number_in_text,
    paper_map,
    resolve_maps_to,
    trust_counts,
)
from papertrace.pipeline.orchestrator import Components
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from papertrace.verification.baselines import LexicalOverlapVerifier

# sample_paragraphs: P1 abstract, P2-P3 introduction, P4-P5 method, P6 results, P7 limitations
LEVEL_OUTPUTS = {
    "summary": {
        "tldr": {"claim": "TraceNet links every generated claim to the paragraphs that support it.", "cites": ["P1"]},
        "key_points": [{"claim": "TraceNet retrieves evidence with a dense bi-encoder.", "cites": ["P4"]},
                       {"claim": "TraceNet wins a Nobel prize for cooking.", "cites": ["P4"]}],
        "key_numbers": [{"value": "68.4", "meaning": "TraceNet improves Recall@10 from 61.2 to 68.4 on QASPER",
                         "cites": ["P6"]},
                        {"value": "99.9", "meaning": "TraceNet improves Recall@10 to 99.9", "cites": ["P6"]}],
        "audience": "Students who use AI summaries.",
    },
    "deep": {
        "sections": [
            {"key": "method", "plain_explanation": [
                {"claim": "TraceNet encodes each paragraph with a bidirectional LSTM.", "cites": ["P4"]},
                {"claim": "It flies to the moon.", "cites": ["P4"]}],
             "analogy": {"text": "Like reading a book forwards and backwards.", "maps_to": "bidirectional LSTM"},
             "why_it_matters": "Context helps."},
            {"key": "results", "plain_explanation": [
                {"claim": "TraceNet improves Recall@10 from 61.2 to 68.4 on the QASPER development set.",
                 "cites": ["P6"]}],
             "analogy": {"text": "Like a sports score.", "maps_to": "quantum gravity"}}],
        "glossary": [{"term": "InfoNCE", "definition": "We train the retriever with an InfoNCE loss using in-batch "
                                                       "negatives.", "cites": ["P5"]}],
    },
    "visual": {
        "method_steps": [
            {"id": "a", "label": "Encode", "detail": "TraceNet encodes each paragraph with a bidirectional LSTM.",
             "cites": ["P4"], "next": ["b"]},
            {"id": "b", "label": "Magic", "detail": "Unicorns sort the paragraphs.", "cites": ["P4"], "next": ["c"]},
            {"id": "c", "label": "Verify", "detail": "A cross-encoder verifier scores each claim against its cited "
                                                     "paragraphs.", "cites": ["P4"]}],
        "results": [{"metric": "Recall@10", "method": "TraceNet", "value": "68.4", "cites": ["P6"],
                     "is_proposed": True},
                    {"metric": "Recall@10", "method": "Baseline", "value": "61.2", "cites": ["P6"]},
                    {"metric": "Recall@10", "method": "Other", "value": "70.1", "cites": ["P6"]}],
        "concepts": {"nodes": ["TraceNet", "bidirectional LSTM"],
                     "edges": [{"source": "TraceNet", "target": "bidirectional LSTM", "relation": "uses",
                                "cites": ["P4"]}]},
    },
}


class LevelStub(Generator):
    name = "stub"
    label = "stub generator"

    def __init__(self):
        self.calls = []

    def generate(self, prompt):
        self.calls.append(prompt.task)
        if prompt.task in LEVEL_OUTPUTS:
            return json.dumps(LEVEL_OUTPUTS[prompt.task])
        if prompt.task == "rewrite":
            return '{"claim": "Still unsupported nonsense about unicorns", "cites": []}'
        raise AssertionError(prompt.task)


@pytest.fixture()
def cfg():
    return load_config("configs/pipeline.yaml")


def comps_with(gen, verifier=LexicalOverlapVerifier(0.7)):
    return Components(Retriever(BM25Scorer()), gen, None, verifier)


def test_number_in_text_requires_the_exact_number():
    texts = ["Recall@10 rises from 61.2 to 68.4 (a 7.2% gain) over 1,000 papers."]
    assert number_in_text("68.4", texts) == 68.4 and number_in_text("7.2%", texts) == 7.2
    assert number_in_text("68", texts) is None and number_in_text("8.4", texts) is None
    assert number_in_text("68.41", texts) is None and number_in_text("high", texts) is None
    assert number_in_text("61.2", []) is None


def test_resolve_maps_to_needs_a_verified_claim():
    claims = [Claim(text="It uses a bidirectional LSTM encoder.", status="supported"),
              Claim(text="A cross-encoder verifier scores claims.", status="withheld"),
              Claim(text="A cross-encoder reranks passages.", status="rewritten")]
    assert resolve_maps_to("bidirectional LSTM", claims) == 0
    assert resolve_maps_to("the cross-encoder", claims) == 2
    assert resolve_maps_to("verifier", claims) is None
    assert resolve_maps_to("the", claims) is None


def test_summary_level_verifies_points_and_numbers(sample_paragraphs, cfg):
    events = []
    res = explain_level(sample_paragraphs, "summary", PRESETS["our_course"], cfg, comps_with(LevelStub()),
                        progress=lambda *e: events.append(e))
    s = res.summary
    assert s.tldr.status == "supported" and s.audience
    assert [p.text for p in s.key_points] == ["TraceNet retrieves evidence with a dense bi-encoder."]
    assert [n.value for n in s.key_numbers] == ["68.4"]
    reasons = [c.original_text for c in res.withheld if c.field == "key_numbers"]
    assert reasons == ["99.9 does not occur in the cited paragraphs"]
    assert res.trust.verified == 3 and res.trust.withheld == 2
    assert [e[0] for e in events if e[1] == "done"] == list(STAGES)
    assert res.meta["profile"]["level"] == "undergraduate"


def test_deep_level_keeps_analogies_only_for_verified_concepts(sample_paragraphs, cfg):
    res = explain_level(sample_paragraphs, "deep", None, cfg, comps_with(LevelStub()))
    sections = {s.key: s for s in res.deep.sections}
    method = sections["method"]
    assert [c.status for c in method.plain_explanation] == ["supported"]
    assert method.analogy.maps_to_claim == 0 and method.title == "How the method works"
    assert sections["results"].analogy is None
    assert any("quantum gravity" in n for n in res.meta["notes"])
    assert res.deep.glossary[0].term == "InfoNCE" and res.deep.glossary[0].definition.verified
    assert any(c.text.startswith("Still unsupported") for c in res.withheld)


def test_deep_level_without_verifier_hides_analogies(sample_paragraphs, cfg):
    res = explain_level(sample_paragraphs, "deep", None, cfg, comps_with(LevelStub(), verifier=None))
    assert all(s.analogy is None for s in res.deep.sections)
    assert res.trust.unverified > 0 and res.trust.verified == 0


def test_visual_level_checks_numbers_and_rewires_withheld_steps(sample_paragraphs, cfg):
    res = explain_level(sample_paragraphs, "visual", None, cfg, comps_with(LevelStub()))
    v = res.visual
    assert [s.id for s in v.method_flow] == ["a", "c"] and v.method_flow[0].next == ["c"]
    assert [(r.method, r.numeric) for r in v.results_chart] == [("TraceNet", 68.4), ("Baseline", 61.2)]
    assert v.results_chart[0].is_proposed
    assert any(c.field == "results_chart" and "70.1" in c.text for c in res.withheld)
    assert [(e.source, e.target) for e in v.concept_edges] == [("tracenet", "bidirectional-lstm")]
    assert {n.label for n in v.concept_nodes} == {"TraceNet", "bidirectional LSTM"}


def test_extractive_generator_only_writes_the_summary(sample_paragraphs, cfg):
    retriever = Retriever(BM25Scorer())
    comps = Components(retriever, ExtractiveGenerator(retriever), None, LexicalOverlapVerifier(0.5))
    res = explain_level(sample_paragraphs, "summary", None, cfg, comps)
    assert res.summary.key_points and all(c.cites for c in res.summary.key_points)
    for level in ("deep", "visual"):
        with pytest.raises(LevelUnavailable):
            explain_level(sample_paragraphs, level, None, cfg, comps)
    with pytest.raises(ValueError):
        explain_level(sample_paragraphs, "poem", None, cfg, comps)


def test_generation_failure_is_reported_not_raised(sample_paragraphs, cfg):
    class Broken(Generator):
        name = "broken"

        def generate(self, prompt):
            return "no json here"

    res = explain_level(sample_paragraphs, "summary", None, cfg, comps_with(Broken()))
    assert res.summary is None and "generation failed" in res.meta["error"]
    assert res.meta["generation_attempts"] == 2


def test_paper_map_and_trust_counts(sample_paragraphs):
    sample_paragraphs[0].role_probs = {"background": 0.1, "objective": 0.7, "method": 0.1, "result": 0.05,
                                       "other": 0.05}
    m = paper_map(sample_paragraphs)
    assert len(m.blocks) == len(sample_paragraphs) and m.blocks[0].role == "objective"
    assert m.role_counts["objective"] == 1 and sum(m.role_counts.values()) == 1
    t = trust_counts([Claim(text="a", status=s) for s in ("supported", "rewritten", "withheld", "unverified")])
    assert (t.verified, t.rewritten, t.withheld, t.unverified) == (1, 1, 1, 1)


def test_cache_keys_and_round_trip(tmp_path, sample_paragraphs):
    h = paper_hash(b"%PDF-1.4 abc")
    assert h == paper_hash(b"%PDF-1.4 abc") and h != paper_hash(sample_paragraphs)
    comps = {"generator": "extractive", "verifier": "m4"}
    k = cache_key(h, "summary", PRESETS["our_course"].key(), comps)
    assert k == cache_key(h, "summary", PRESETS["our_course"].key(), dict(reversed(comps.items())))
    assert k != cache_key(h, "deep", PRESETS["our_course"].key(), comps)
    assert k != cache_key(h, "summary", PRESETS["beginner"].key(), comps)
    assert k != cache_key(h, "summary", PRESETS["our_course"].key(), {**comps, "generator": "zero_shot"})
    cache = ResultCache(tmp_path)
    assert cache.get(k) is None
    assert cache.put(k, LevelResult(level="summary", meta={"x": 1}))
    assert cache.get(k).meta == {"x": 1}
    assert not cache.put("bad", LevelResult(level="summary", meta={"error": "generation failed"}))
    (tmp_path / "broken.json").write_text("{")
    assert cache.get("broken") is None
