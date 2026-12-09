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
