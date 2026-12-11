import json

import pytest

from papertrace.common.schema import Paragraph
from papertrace.generation.backends import GeneratorError
from papertrace.generation.decoding import DecodeError, generate_with_retry
from papertrace.generation.extractive import ExtractiveGenerator
from papertrace.generation.levels import (
    DEEP_SECTION_KEYS,
    LEVEL_PARTS,
    MAX_CONCEPT_NODES,
    build_level_prompt,
    decode_deep,
    decode_summary,
    decode_visual,
)
from papertrace.generation.profile import PRESETS, TOPICS, ReaderProfile, profile_instructions
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from tests.generation._shared import P

RESULTS = Paragraph(id="P3", section="Results", text="Our model reaches 68.4 F1 on QASPER, compared with 61.2 for "
                                                     "the BM25 baseline. Training takes two hours.")


def test_profile_instructions_skip_known_topics_and_presets_are_valid():
    text = profile_instructions(PRESETS["our_course"])
    assert "already knows: Python" in text and "Transformers" in text.split("may not know")[0]
    assert "Linear algebra" in text.split("may not know")[1]
    beginner = profile_instructions(ReaderProfile(level="beginner", known_topics=[], free_text="I like cooking"))
    assert "first-year" in beginner and "I like cooking" in beginner
    assert ReaderProfile(known_topics=["rag", "unknown-topic", "rag"]).known_topics == ["rag"]
    assert set(PRESETS["researcher"].known_topics) == set(TOPICS)
    assert ReaderProfile().key() == ReaderProfile().key()
    assert ReaderProfile(level="researcher").key() != ReaderProfile().key()


@pytest.mark.parametrize("level", ["summary", "deep", "visual"])
def test_level_prompt_lists_evidence_profile_and_schema(level):
    evidence = {part.key: [P[0], RESULTS] for part in LEVEL_PARTS[level]}
    prompt = build_level_prompt(level, evidence, PRESETS["beginner"], title="TraceNet")
    assert prompt.task == level and "[P1]" in prompt.text and "[P3]" in prompt.text
    assert "first-year" in prompt.text and "Return JSON" in prompt.text
    assert set(prompt.evidence) == {part.key for part in LEVEL_PARTS[level]}
    with pytest.raises(ValueError):
        build_level_prompt("poem", evidence, None)


def test_decode_summary_repairs_and_validates():
    raw = ("```json\n{\"tldr\": {\"claim\": \"A verifier checks claims.\", \"cites\": [\"P1\"]},"
           " \"key_points\": [\"It uses a cross-encoder [P1].\", {\"claim\": \"Accuracy improves.\", \"cites\": [2]}],"
           " \"key_numbers\": [{\"value\": 68.4, \"meaning\": \"F1 on QASPER\", \"cites\": \"P3\"}, {\"value\": \"\"}],"
           " \"audience\": \"Students.\",}\n```")
    out = decode_summary(raw)
    assert out.tldr.cites == ["P1"] and out.key_points[0].cites == ["P1"] and out.key_points[1].cites == ["P2"]
    assert out.key_numbers[0].value == "68.4" and out.key_numbers[0].cites == ["P3"] and len(out.key_numbers) == 1
    with pytest.raises(DecodeError):
        decode_summary('{"audience": "x"}')


def test_decode_deep_keeps_known_sections_and_analogies_need_maps_to():
    raw = json.dumps({"sections": [
        {"key": "method", "plain_explanation": [{"claim": "A cross-encoder scores claims.", "cites": ["P1"]}],
         "analogy": {"text": "Like a referee.", "maps_to": "cross-encoder"}, "why_it_matters": "Trust."},
        {"key": "problem", "plain_explanation": [], "analogy": {"text": "No target."}},
        {"key": "dessert", "plain_explanation": []}],
        "glossary": [{"term": "cross-encoder", "definition": "A model reading both texts.", "cites": ["P1"]},
                     {"term": "empty"}]})
    out = decode_deep(raw)
    assert [s.key for s in out.sections] == ["method", "problem"]
    assert out.sections[0].analogy.maps_to == "cross-encoder" and out.sections[1].analogy is None
    assert [g.term for g in out.glossary] == ["cross-encoder"] and out.glossary[0].definition.cites == ["P1"]
    assert set(DEEP_SECTION_KEYS) == {"problem", "idea", "method", "experiments", "results", "limitations"}
    with pytest.raises(DecodeError):
        decode_deep('{"sections": []}')


def test_decode_visual_filters_relations_and_caps_nodes():
    raw = json.dumps({
        "method_steps": [{"id": "a", "label": "Encode", "detail": "Encode paragraphs.", "cites": ["P1"], "next": "b"},
                         {"label": "Verify", "detail": "Score claims.", "cites": ["P1"]}],
        "results": [{"metric": "F1", "method": "Ours", "value": "68.4", "cites": ["P3"], "is_proposed": True},
                    {"metric": "F1", "value": "61.2"}],
        "concepts": {"nodes": [f"n{i}" for i in range(20)],
                     "edges": [{"source": "n1", "target": "n2", "relation": "uses", "cites": ["P1"]},
                               {"source": "n1", "target": "n3", "relation": "loves", "cites": ["P1"]}]}})
    out = decode_visual(raw)
    assert [s.id for s in out.method_steps] == ["a", "s2"] and out.method_steps[0].next == ["b"]
    assert len(out.results) == 1 and out.results[0].is_proposed
    assert len(out.concept_nodes) == MAX_CONCEPT_NODES and [e.relation for e in out.concept_edges] == ["uses"]
    with pytest.raises(DecodeError):
        decode_visual('{"method_steps": [], "results": []}')


def test_generate_with_retry_regenerates_once_for_levels():
    outputs = iter(["not json", json.dumps({"tldr": {"claim": "A verifier.", "cites": ["P1"]}})])
    out, raws, err = generate_with_retry(lambda: next(outputs), decode_summary)
    assert out.tldr.claim == "A verifier." and len(raws) == 2 and err is None


def test_extractive_writes_summary_only_by_copying_sentences():
    gen = ExtractiveGenerator(Retriever(BM25Scorer()), min_words=3)
    assert gen.levels == ("summary",)
    evidence = {part.key: [P[0], P[1], RESULTS] for part in LEVEL_PARTS["summary"]}
    out = decode_summary(gen.generate(build_level_prompt("summary", evidence, None)))
    texts = {p.text for p in (P[0], P[1], RESULTS)}
    assert out.tldr and any(out.tldr.claim in t for t in texts)
    assert out.key_points and all(any(k.claim in t for t in texts) for k in out.key_points)
    assert {n.value for n in out.key_numbers} <= {"68.4", "61.2"} and out.key_numbers
    assert all(n.meaning in RESULTS.text for n in out.key_numbers)
    assert out.audience == ""
    for level in ("deep", "visual"):
        with pytest.raises(GeneratorError):
            gen.generate(build_level_prompt(level, {}, None))
