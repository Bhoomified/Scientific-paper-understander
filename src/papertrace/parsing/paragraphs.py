"""Paragraph post-processing: cleaning, merging fragments, splitting long blocks and assigning ids."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from papertrace.common.schema import Paragraph
from papertrace.common.text import normalize_text, split_sentences

CAPTION_RE = re.compile(r"^(fig(ure)?|table|tab)\.?\s*[\dIVX]+[a-z]?\s*[.:|]", re.I)
CAPTION_SUFFIX = " (caption)"


def is_caption(text: str) -> bool:
    """``Figure 2: ...``, ``Fig. 3.``, ``Table IV: ...``: captions stay separate paragraphs."""
    return bool(CAPTION_RE.match(text.strip()))


@dataclass
class RawParagraph:
    section: str
    page: int
    text: str
    kind: str = "text"  # "text" or "caption"
    boxes: list[list[float]] = field(default_factory=list)  # [page, x0, y0, x1, y1], normalised to the page


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!", ":", ".)", '."'))


def join_text(a: str, b: str) -> str:
    """Join two fragments, undoing a hyphenated line break (``eval-`` + ``uated`` -> ``evaluated``)."""
    if a.endswith("-") and len(a) > 1 and a[-2].isalpha() and b[:1].islower():
        return a[:-1] + b
    return f"{a} {b}"


def split_long(text: str, max_words: int) -> list[str]:
    """Split a paragraph at sentence boundaries so each piece has at most ``max_words`` words."""
    if len(text.split()) <= max_words:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    for sent in split_sentences(text):
        n = len(sent.split())
        if current and count + n > max_words:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def finalize_paragraphs(raws: Iterable[RawParagraph], min_chars: int = 40, max_words: int = 220,
                        id_prefix: str = "P", merge_continuations: bool = True) -> list[Paragraph]:
    """Clean raw blocks, merge fragments into neighbours and number them ``P1..Pn``."""
    merged: list[RawParagraph] = []
    for raw in raws:
        text = normalize_text(raw.text)
        if not text:
            continue
        kind = "caption" if raw.kind == "caption" or is_caption(text) else "text"
        prev = merged[-1] if merged else None
        same_section = prev is not None and prev.section == raw.section and prev.kind == kind == "text"
        # A block that continues an unfinished sentence (column or page break) joins its predecessor;
        # captions never merge with body text, so a citation of a caption points at the caption alone.
        if merge_continuations and same_section and (not _ends_sentence(prev.text) or len(prev.text) < min_chars):
            prev.text = join_text(prev.text, text)
            prev.boxes.extend(raw.boxes)
            continue
        merged.append(RawParagraph(raw.section, raw.page, text, kind, list(raw.boxes)))
    # A trailing fragment that is still too short joins the previous paragraph of its section.
    cleaned: list[RawParagraph] = []
    for raw in merged:
        if (raw.kind == "text" and len(raw.text) < min_chars and cleaned and cleaned[-1].section == raw.section
                and cleaned[-1].kind == "text"):
            cleaned[-1].text = join_text(cleaned[-1].text, raw.text)
            cleaned[-1].boxes.extend(raw.boxes)
        else:
            cleaned.append(raw)
    out: list[Paragraph] = []
    for raw in cleaned:
        for piece in split_long(raw.text, max_words):
            if piece.strip():
                section = raw.section + (CAPTION_SUFFIX if raw.kind == "caption" else "")
                out.append(Paragraph(id=f"{id_prefix}{len(out) + 1}", section=section, page=raw.page, text=piece,
                                     boxes=raw.boxes))
    return out


def paragraphs_from_sections(sections: Sequence[tuple[str, Sequence[str]]], **kwargs) -> list[Paragraph]:
    """Build paragraphs from ``[(section_name, [paragraph_text, ...]), ...]`` (e.g. QASPER full text)."""
    raws = [RawParagraph(name or "", 0, text) for name, texts in sections for text in texts if text and text.strip()]
    kwargs.setdefault("min_chars", 1)
    kwargs.setdefault("merge_continuations", False)
    return finalize_paragraphs(raws, **kwargs)


def paragraphs_from_sentences(sentences: Sequence[str], sentences_per_paragraph: int = 4,
                              section: str = "") -> list[Paragraph]:
    """Group consecutive sentences into fixed-size paragraphs (for sentence-level corpora such as SciTLDR)."""
    out = []
    for i in range(0, len(sentences), sentences_per_paragraph):
        text = normalize_text(" ".join(sentences[i : i + sentences_per_paragraph]))
        if text:
            out.append(Paragraph(id=f"P{len(out) + 1}", section=section, page=0, text=text))
    return out


def paragraph_index(paragraphs: Sequence[Paragraph]) -> dict[str, Paragraph]:
    return {p.id: p for p in paragraphs}
