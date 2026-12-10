import json

import pytest

from papertrace.generation.backends import GeneratorError, create_generator
from papertrace.generation.extractive import ExtractiveGenerator
from papertrace.generation.prompts import build_card_prompt, build_qa_prompt
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from tests.generation._shared import P


def test_extractive_generator_copies_sentences_with_cites():
    gen = ExtractiveGenerator(Retriever(BM25Scorer()), min_words=3)
    prompt = build_card_prompt({"tldr": P, "method": [P[0]], "results": [P[1]], "setup": []})
    out = json.loads(gen.generate(prompt))
    assert out["fields"]["results"] == [{"claim": P[1].text, "cites": ["P2"]}]
    assert out["fields"]["method"][0]["cites"] == ["P1"] and out["fields"]["setup"] == []
    assert out["tldr"]
    qa = json.loads(gen.generate(build_qa_prompt("How much does accuracy improve?", P)))
    assert qa["cites"] == ["P2"]
    with pytest.raises(GeneratorError):
        gen.generate("plain string prompt")
    assert not gen.supports_rewrite


def test_create_generator_auto_falls_back_to_labelled_extractive(monkeypatch):
    monkeypatch.delenv("PAPERTRACE_LLM_BASE_URL", raising=False)
    gen = create_generator({"backend": "auto"}, retriever=Retriever(BM25Scorer()))
    assert gen.name == "extractive" and "baseline" in gen.label
    with pytest.raises(GeneratorError):
        create_generator({"backend": "extractive"})
    with pytest.raises(GeneratorError):
        create_generator({"backend": "gpt"}, retriever=Retriever(BM25Scorer()))
