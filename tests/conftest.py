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
