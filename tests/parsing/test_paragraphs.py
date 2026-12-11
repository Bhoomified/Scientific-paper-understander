import pytest

from papertrace.parsing.grobid_client import GrobidError, tei_to_paragraphs
from papertrace.parsing.paragraphs import (
    RawParagraph,
    finalize_paragraphs,
    is_caption,
    paragraphs_from_sections,
    paragraphs_from_sentences,
    split_long,
)


def test_finalize_merges_continuations_and_fragments():
    raws = [
        RawParagraph("Intro", 1, "This sentence continues across a"),
        RawParagraph("Intro", 2, "page break and ends here."),
        RawParagraph("Intro", 2, "A complete second paragraph that is long enough to stand alone."),
        RawParagraph("Intro", 2, "Tiny bit."),
        RawParagraph("Method", 2, "The method section starts with a full sentence of reasonable length."),
    ]
    paras = finalize_paragraphs(raws, min_chars=20)
    assert [p.text for p in paras] == [
        "This sentence continues across a page break and ends here.",
        "A complete second paragraph that is long enough to stand alone. Tiny bit.",
        "The method section starts with a full sentence of reasonable length.",
    ]
    assert [p.id for p in paras] == ["P1", "P2", "P3"]
    assert paras[0].page == 1


def test_split_long():
    text = " ".join(f"Sentence number {i} is here." for i in range(10))
    chunks = split_long(text, max_words=10)
    assert all(len(c.split()) <= 10 for c in chunks) and len(chunks) == 5
    assert split_long("short one.", 10) == ["short one."]


def test_from_sections_and_sentences():
    paras = paragraphs_from_sections([("A", ["x" * 5, "y" * 5]), ("B", ["", "z" * 5])])
    assert [p.section for p in paras] == ["A", "A", "B"]
    sents = paragraphs_from_sentences([f"S{i}." for i in range(9)], sentences_per_paragraph=4)
    assert len(sents) == 3 and sents[-1].text == "S8."


TEI = """<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><profileDesc><abstract><div>
<p>We propose a verified explanation system for research papers.</p></div></abstract></profileDesc>
</teiHeader><text><body><div><head n="1">Introduction</head>
<p>Students read papers through generated summaries that may be unsupported.</p></div>
<div><head n="2">Method</head><p>We combine retrieval with a verifier that checks claims.</p></div>
</body></text></TEI>"""


def test_tei_to_paragraphs():
    paras = tei_to_paragraphs(TEI, min_chars=10)
    assert [p.section for p in paras] == ["Abstract", "1 Introduction", "2 Method"]
    with pytest.raises(GrobidError):
        tei_to_paragraphs("<not-xml")


def test_captions_stay_separate():
    assert is_caption("Figure 2: Accuracy by dataset") and is_caption("Fig. 3. Overview") and is_caption("Table IV | x")
    assert not is_caption("Tables are useful.") and not is_caption("Figure out the answer.")
    raws = [RawParagraph("Results", 3, "Our model reaches 68.4 Recall@10 on the test split as shown in"),
            RawParagraph("Results", 3, "Table 2: Recall@10 of all retrievers"),
            RawParagraph("Results", 3, "which is higher than every baseline we tried."),
            RawParagraph("Results", 3, "Figure 3: Short.")]
    paras = finalize_paragraphs(raws, min_chars=40)
    assert [p.section for p in paras] == ["Results", "Results (caption)", "Results", "Results (caption)"]
    assert paras[1].text == "Table 2: Recall@10 of all retrievers" and paras[3].text == "Figure 3: Short."


def test_join_text_undoes_hyphenated_breaks_only():
    from papertrace.parsing.paragraphs import join_text

    assert join_text("will be eval-", "uated on QASPER") == "will be evaluated on QASPER"
    assert join_text("a state-of-the-", "Art model") == "a state-of-the- Art model"
    assert join_text("score -", "and more") == "score - and more"
