"""Text normalisation, tokenisation and sentence splitting shared by every module."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[A-Za-z]+(?:[-'][A-Za-z]+)*|\d+(?:[.,]\d+)*%?|[^\sA-Za-z\d]")
_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?%?")
# Abbreviations that end with a period but do not end a sentence.
_ABBREV = {"e.g", "i.e", "et al", "fig", "figs", "eq", "eqs", "sec", "tab", "vs", "cf", "resp", "approx",
           "no", "dr", "mr", "ms", "al", "ref", "refs", "appx", "ch"}
_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
STOPWORDS = frozenset(
    """a an the and or but if then else of to in on for with by from at as is are was were be been being this that
    these those it its we our they their there here which who whom whose what when where why how than such into
    over under between through during about against also can could may might will would should do does did done
    has have had not no nor so very more most less least only own same both each few other some any all""".split()
)


def normalize_text(text: str) -> str:
    """NFKC-normalise, drop control characters, join hyphenated line breaks, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = "".join(" " if unicodedata.category(ch)[0] == "C" and ch != "\n" else ch for ch in text)
    return _WS.sub(" ", text).strip()


def normalize_title(title: str) -> str:
    """Lower-case alphanumeric form used to detect the same paper across datasets."""
    return " ".join(_WORD.findall(normalize_text(title).lower()))


def tokenize(text: str, lower: bool = True) -> list[str]:
    """Word-level tokens (words, numbers, punctuation)."""
    text = normalize_text(text)
    if lower:
        text = text.lower()
    return _TOKEN.findall(text)


def content_words(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens without stopwords (used by lexical baselines and BM25)."""
    return [w for w in _WORD.findall(normalize_text(text).lower()) if w not in STOPWORDS]


def find_numbers(text: str) -> list[str]:
    return _NUMBER.findall(text)


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter that respects common scientific abbreviations."""
    text = normalize_text(text)
    if not text:
        return []
    pieces = _SENT_END.split(text)
    sentences: list[str] = []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if sentences:
            prev = sentences[-1]
            last_word = prev.rstrip(".").split(" ")[-1].lower() if prev.endswith(".") else ""
            if last_word in _ABBREV or re.fullmatch(r"[a-z]", last_word or "-"):
                sentences[-1] = f"{prev} {piece}"
                continue
        sentences.append(piece)
    return sentences
