"""Shared offline fixtures: a generated PDF, tiny corpora for every model."""

from __future__ import annotations

import pytest

SAMPLE_SECTIONS = [
    ("Abstract", [
        "We study claim verification for scientific papers. We propose TraceNet, a model that links every "
        "generated claim to the paragraphs that support it.",
    ]),
    ("1 Introduction", [
        "Readers increasingly rely on generated summaries of research papers. However, such summaries often "
        "contain statements that the paper does not support, which misleads students.",
        "Our objective is to generate explanations whose every claim is verified against the source paper.",
    ]),
    ("2 Method", [
        "TraceNet encodes each paragraph with a bidirectional LSTM and retrieves evidence with a dense "
        "bi-encoder. A cross-encoder verifier scores each claim against its cited paragraphs.",
        "We train the retriever with an InfoNCE loss using in-batch negatives and one BM25 hard negative.",
    ]),
    ("3 Results", [
        "TraceNet improves Recall@10 from 61.2 to 68.4 on the QASPER development set. The verifier reaches "
        "a balanced accuracy of 81.5 percent on synthetic errors.",
    ]),
    ("4 Limitations", [
        "Our evaluation covers only computer science papers written in English, and the verifier struggles "
        "with claims that require reading tables.",
    ]),
    ("References", ["[1] A. Author. A paper about something. In Proceedings, 2020."]),
]


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    from papertrace.parsing.pdf_parser import write_pdf

    path = tmp_path_factory.mktemp("pdf") / "sample.pdf"
    return write_pdf(path, "TraceNet: Verified Explanations of Papers", SAMPLE_SECTIONS)


@pytest.fixture()
def sample_paragraphs():
    from papertrace.parsing.paragraphs import paragraphs_from_sections

    return paragraphs_from_sections([s for s in SAMPLE_SECTIONS if s[0] != "References"])


ROLE_SENTENCES = {
    "background": ["Neural models are widely used for text tasks.", "Prior work studies parsing of documents."],
    "objective": ["In this paper we aim to improve summary faithfulness.", "Our goal is to verify claims."],
    "method": ["We train a bidirectional LSTM encoder with dropout.", "We use a contrastive loss with negatives."],
    "result": ["Our model improves accuracy by 5 points.", "Results show large gains over the baseline."],
    "other": ["Code is available online.", "We thank the reviewers."],
}


@pytest.fixture(scope="session")
def tiny_csabstruct(tmp_path_factory):
    """Six small abstracts per split following background -> objective -> method -> result -> other."""
    import json
    import random

    root = tmp_path_factory.mktemp("csabstruct")
    order = ["background", "objective", "method", "result", "other"]
    for split, n in (("train", 12), ("dev", 4), ("test", 4)):
        rng = random.Random(split)
        with (root / f"{split}.jsonl").open("w") as fh:
            for i in range(n):
                labels = [lab for lab in order if lab != "other" or i % 2 == 0]
                sents = [rng.choice(ROLE_SENTENCES[lab]) for lab in labels]
                fh.write(json.dumps({"abstract_id": i, "sentences": sents, "labels": labels}) + "\n")
    return root


@pytest.fixture(scope="session")
def tiny_hf_dir(tmp_path_factory):
    """A randomly initialised 1-layer BERT and its tokenizer saved locally (no network needed)."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    d = tmp_path_factory.mktemp("tiny_bert")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(
        {w.strip(".,").lower() for sents in ROLE_SENTENCES.values() for s in sents for w in s.split()})
    (d / "vocab.txt").write_text("\n".join(words) + "\n")
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    cfg = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=37, max_position_embeddings=128)
    BertModel(cfg).save_pretrained(d)
    return d
