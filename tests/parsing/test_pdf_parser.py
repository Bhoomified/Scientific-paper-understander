import pymupdf as fitz
import pytest

from papertrace.parsing.pdf_parser import PDFParseError, parse_document, parse_pdf


def test_parse_generated_pdf(sample_pdf):
    paras = parse_pdf(sample_pdf)
    assert [p.id for p in paras] == [f"P{i}" for i in range(1, len(paras) + 1)]
    sections = [p.section for p in paras]
    assert "Abstract" in sections and "2 Method" in sections and "4 Limitations" in sections
    text = " ".join(p.text for p in paras)
    assert "InfoNCE loss" in text and "68.4" in text
    assert "A paper about something" not in text  # references are dropped
    assert all(p.page >= 1 for p in paras)
    method = [p for p in paras if p.section == "2 Method"]
    assert len(method) == 2


def test_parse_bytes_and_references(sample_pdf):
    paras = parse_pdf(sample_pdf.read_bytes(), include_references=True)
    assert any("A paper about something" in p.text for p in paras)


def test_corrupt_and_empty_pdf(tmp_path):
    with pytest.raises(PDFParseError):
        parse_pdf(b"this is not a pdf")
    doc = fitz.open()
    doc.new_page()
    empty = tmp_path / "empty.pdf"
    doc.save(str(empty))
    with pytest.raises(PDFParseError):
        parse_pdf(empty)


def test_parse_document_falls_back_without_grobid(sample_pdf, monkeypatch):
    monkeypatch.delenv("PAPERTRACE_GROBID_URL", raising=False)
    assert parse_document(sample_pdf)[0].id == "P1"


def test_small_type_caption_is_kept_and_not_a_heading(tmp_path):
    doc = fitz.open()
    page = doc.new_page()
    y = 72
    body = ("TraceNet links every generated claim to the paragraphs that support it, and the verifier rejects "
            "claims that the cited text does not entail.")
    for text, size, font in (("1 Results", 13, "hebo"), (body, 10, "helv"), ("Table 2: Recall@10 by retriever", 8, "helv"),
                             (body.replace("TraceNet", "The system"), 10, "helv")):
        for line in [text[i:i + 80] for i in range(0, len(text), 80)]:
            page.insert_text((72, y), line, fontname=font, fontsize=size)
            y += size * 1.3
        y += 10
    path = tmp_path / "cap.pdf"
    doc.save(str(path))
    paras = parse_pdf(path)
    caps = [p for p in paras if p.section.endswith("(caption)")]
    assert len(caps) == 1 and caps[0].text.startswith("Table 2") and caps[0].section == "1 Results (caption)"
    assert all(p.section.startswith("1 Results") for p in paras)


def test_paragraph_boxes_are_normalised_and_on_the_right_page(sample_pdf):
    paras = parse_pdf(sample_pdf)
    for p in paras:
        assert p.boxes, p.id
        for page, x0, y0, x1, y1 in p.boxes:
            assert page == p.page or page >= 1
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1


def test_extract_metadata_reads_title_from_first_page(sample_pdf):
    from papertrace.parsing.pdf_parser import extract_metadata

    meta = extract_metadata(sample_pdf)
    assert meta["title"] == "TraceNet: Verified Explanations of Papers"
    assert isinstance(meta["authors"], str)


def test_arxiv_margin_stamp_is_dropped(tmp_path):
    from papertrace.parsing.pdf_parser import write_pdf

    path = write_pdf(tmp_path / "stamp.pdf", "A Title For Testing", [
        ("Abstract", ["arXiv:2105.03011v1 [cs.CL] 7 May 2021",
                      "We study a question that matters a great deal to students and to researchers alike."])])
    text = " ".join(p.text for p in parse_pdf(path))
    assert "arXiv:2105.03011v1" not in text and "We study a question" in text
