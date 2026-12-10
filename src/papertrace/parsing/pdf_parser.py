"""PyMuPDF-based PDF parser that recovers sections and paragraphs.

The parser uses font statistics: the dominant font size is body text, larger or bold short lines
without final punctuation are headings, repeated top/bottom lines are running headers/footers.
Text after a References/Bibliography heading is dropped by default.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import pymupdf as fitz

from papertrace.common.logging import get_logger
from papertrace.common.schema import Paragraph
from papertrace.parsing.paragraphs import RawParagraph, finalize_paragraphs, is_caption

log = get_logger(__name__)

KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "method", "methods", "methodology", "approach",
    "model", "experiments", "experimental setup", "results", "evaluation", "discussion", "analysis",
    "conclusion", "conclusions", "limitations", "future work", "acknowledgements", "acknowledgments",
    "references", "bibliography", "appendix",
}
STOP_HEADINGS = {"references", "bibliography"}
_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+[A-Z][^\n]{0,80}$")
_PAGE_NUM = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.I)
_ARXIV_STAMP = re.compile(r"^arXiv:\d{4}\.\d{4,5}(v\d+)?\s+\[[\w.-]+\]", re.I)  # the margin stamp arXiv adds


class PDFParseError(ValueError):
    """Raised when a file cannot be opened as a PDF or contains no extractable text."""


def _open(source: str | Path | bytes) -> fitz.Document:
    try:
        if isinstance(source, (bytes, bytearray)):
            return fitz.open(stream=bytes(source), filetype="pdf")
        return fitz.open(str(source), filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several exception types for corrupt files
        raise PDFParseError(f"cannot open PDF: {exc}") from exc


def _blocks(doc: fitz.Document) -> list[dict]:
    out = []
    for page_no, page in enumerate(doc, start=1):
        height = page.rect.height or 1.0
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type", 0) != 0:
                continue
            lines, sizes, bold_chars, chars = [], [], 0, 0
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                text = "".join(s.get("text", "") for s in spans)
                if text.strip():
                    lines.append(text.strip())
                for s in spans:
                    n = len(s.get("text", "").strip())
                    chars += n
                    sizes.extend([round(s.get("size", 0.0), 1)] * n)
                    if s.get("flags", 0) & 16 or "bold" in s.get("font", "").lower():
                        bold_chars += n
            if not lines:
                continue
            text = ""
            for ln in lines:  # de-hyphenate across line breaks
                if text.endswith("-") and ln[:1].islower():
                    text = text[:-1] + ln
                else:
                    text = f"{text} {ln}" if text else ln
            x0, y0, x1, y1 = block["bbox"]
            width = page.rect.width or 1.0
            box = [page_no, round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)]
            out.append({"page": page_no, "text": text.strip(), "size": Counter(sizes).most_common(1)[0][0] if sizes else 0,
                        "bold": chars > 0 and bold_chars / chars > 0.6, "top": y0 / height, "bottom": y1 / height,
                        "box": box})
    return out


def _running_lines(blocks: Sequence[dict], n_pages: int) -> set[str]:
    """Text that repeats near the page edge on at least half the pages (headers/footers)."""
    if n_pages < 2:
        return set()
    counts: Counter[str] = Counter()
    for b in blocks:
        if b["top"] < 0.06 or b["bottom"] > 0.94:
            counts[re.sub(r"\d+", "#", b["text"].lower())] += 1
    return {k for k, c in counts.items() if c >= max(2, n_pages // 2)}


def _is_heading(block: dict, body_size: float) -> bool:
    text = block["text"].strip()
    words = text.split()
    if not words or len(words) > 14 or len(text) > 100:
        return False
    plain = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+", "", text).strip().rstrip(".:").lower()
    if plain in KNOWN_HEADINGS and (block["bold"] or block["size"] > body_size + 0.4 or text[:1].isdigit()
                                     or text.isupper() or len(words) <= 3):
        return True
    if text.endswith((".", ",", ";")) and not _NUMBERED.match(text):
        return False
    larger = block["size"] >= body_size + 1.0
    return (larger or block["bold"]) and (bool(_NUMBERED.match(text)) or text[:1].isupper())


def _clean_heading(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().rstrip(".:")


def parse_pdf(source: str | Path | bytes, include_references: bool = False, min_chars: int = 40,
              max_words: int = 220) -> list[Paragraph]:
    """Parse a PDF into paragraphs with section names and page numbers."""
    doc = _open(source)
    try:
        blocks = _blocks(doc)
        n_pages = doc.page_count
    finally:
        doc.close()
    if not blocks:
        raise PDFParseError("PDF contains no extractable text (scanned PDFs need OCR first)")
    size_hist: Counter[float] = Counter()
    for b in blocks:
        size_hist[b["size"]] += len(b["text"])
    body_size = size_hist.most_common(1)[0][0]
    running = _running_lines(blocks, n_pages)
    section = "Front matter"
    raws: list[RawParagraph] = []
    for b in blocks:
        text = b["text"]
        if _PAGE_NUM.match(text) or _ARXIV_STAMP.match(text) or re.sub(r"\d+", "#", text.lower()) in running:
            continue
        caption = is_caption(text)
        if not caption and _is_heading(b, body_size):
            section = _clean_heading(text)
            plain = re.sub(r"^[\dIVX.]+\s+", "", section).lower()
            if plain in STOP_HEADINGS and not include_references:
                break
            continue
        if not caption and b["size"] < body_size - 1.5 and len(text) < 200:
            continue  # footnotes and affiliations in small type (captions are kept: results often live there)
        raws.append(RawParagraph(section, b["page"], text, "caption" if caption else "text", [b["box"]]))
    paragraphs = finalize_paragraphs(raws, min_chars=min_chars, max_words=max_words)
    if not paragraphs:
        raise PDFParseError("no paragraphs could be recovered from the PDF")
    return paragraphs


_AFFILIATION = re.compile(r"universit|institut|school|department|laborator|\\blab\\b|college|@|inc\\.|corporation|research\\b",
                          re.I)


def _title_from_blocks(blocks: Sequence[dict]) -> tuple[str, str]:
    """Largest consecutive text at the top of page 1 is the title; same-size lines right below it the authors."""
    top = [b for b in blocks if b["top"] < 0.45 and 4 <= len(b["text"]) <= 250
           and b["box"][3] - b["box"][1] > 0.15 and not b["text"].lower().startswith("arxiv:")]
    if not top:
        return "", ""
    order = sorted(top, key=lambda b: b["top"])
    size = max(b["size"] for b in order)
    start = next(i for i, b in enumerate(order) if b["size"] == size)
    i, title_parts = start, []
    while i < len(order) and order[i]["size"] == size:
        title_parts.append(order[i]["text"])
        i += 1
    author_parts: list[str] = []
    if i < len(order):
        author_size = order[i]["size"]
        while (i < len(order) and order[i]["size"] == author_size and not _AFFILIATION.search(order[i]["text"])
               and not order[i]["text"].lower().startswith("abstract") and len(author_parts) < 3):
            author_parts.append(order[i]["text"])
            i += 1
    authors = re.sub(r"[♣♦♠♥∗*†‡§¶]|(?<=[a-z])\d+", "", " ".join(author_parts))
    return " ".join(title_parts), authors


def extract_metadata(source: str | Path | bytes) -> dict:
    """Title and author line of a paper: PDF metadata when present, else the largest text on page 1."""
    doc = _open(source)
    try:
        meta_title = (doc.metadata or {}).get("title", "") or ""
        meta_author = (doc.metadata or {}).get("author", "") or ""
        blocks = [b for b in _blocks(doc) if b["page"] == 1] if doc.page_count else []
    finally:
        doc.close()
    title, authors = meta_title.strip(), meta_author.strip()
    if blocks and (len(title) < 8 or title.lower().startswith(("microsoft word", "untitled", "arxiv"))):
        title, first_authors = _title_from_blocks(blocks)
        authors = authors or first_authors
    norm = lambda t: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t)).strip()  # noqa: E731
    return {"title": norm(title), "authors": norm(authors)}


def parse_document(source: str | Path | bytes, grobid_url: str | None = None, **kwargs) -> list[Paragraph]:
    """Parse with GROBID when a server URL is configured, otherwise (or on failure) with PyMuPDF."""
    url = grobid_url or os.environ.get("PAPERTRACE_GROBID_URL")
    if url:
        from papertrace.parsing.grobid_client import GrobidClient, GrobidError

        data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
        try:
            return GrobidClient(url).parse(bytes(data))
        except GrobidError as exc:
            log.warning("GROBID failed (%s); falling back to PyMuPDF", exc)
    return parse_pdf(source, **kwargs)


def write_pdf(path: str | Path, title: str, sections: Sequence[tuple[str, Sequence[str]]],
              page_size: tuple[float, float] = (612, 792)) -> Path:
    """Render a simple single-column paper (title, headings, paragraphs) to PDF.

    Used to build test fixtures and the synthetic end-to-end PDFs when real PDFs are unreachable.
    """
    width, height = page_size
    margin, body_size, head_size, title_size = 72, 10.0, 13.0, 16.0
    doc = fitz.open()
    page = doc.new_page(width=width, height=height)
    y = margin

    def new_page():
        nonlocal page, y
        page = doc.new_page(width=width, height=height)
        y = margin

    def write_lines(text: str, size: float, font: str, gap_after: float):
        nonlocal y
        words = text.split()
        line = ""
        lines = []
        for w in words:
            cand = f"{line} {w}".strip()
            if fitz.get_text_length(cand, fontname=font, fontsize=size) > width - 2 * margin and line:
                lines.append(line)
                line = w
            else:
                line = cand
        if line:
            lines.append(line)
        for ln in lines:
            if y + size * 1.3 > height - margin:
                new_page()
            page.insert_text((margin, y + size), ln, fontname=font, fontsize=size)
            y += size * 1.3
        y += gap_after

    write_lines(title, title_size, "hebo", 14)
    for heading, paras in sections:
        if y + 3 * head_size > height - margin:
            new_page()
        write_lines(heading, head_size, "hebo", 4)
        for para in paras:
            write_lines(para, body_size, "helv", 8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    doc.close()
    return path
