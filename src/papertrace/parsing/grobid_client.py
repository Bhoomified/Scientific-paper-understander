"""Optional GROBID client: used when a GROBID server URL is configured (better section structure)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

from papertrace.common.schema import Paragraph
from papertrace.parsing.paragraphs import RawParagraph, finalize_paragraphs

TEI = "{http://www.tei-c.org/ns/1.0}"


class GrobidError(RuntimeError):
    """The GROBID server could not be reached or returned unusable TEI."""


def _text(el: ET.Element) -> str:
    return " ".join("".join(el.itertext()).split())


def tei_to_paragraphs(tei_xml: str, min_chars: int = 40) -> list[Paragraph]:
    """Convert GROBID TEI XML into paragraphs (abstract first, then body divisions)."""
    try:
        root = ET.fromstring(tei_xml)
    except ET.ParseError as exc:
        raise GrobidError(f"invalid TEI XML: {exc}") from exc
    raws: list[RawParagraph] = []
    for p in root.iter(f"{TEI}abstract"):
        for para in p.iter(f"{TEI}p"):
            raws.append(RawParagraph("Abstract", 1, _text(para)))
    body = root.find(f".//{TEI}body")
    if body is not None:
        for div in body.iter(f"{TEI}div"):
            head = div.find(f"{TEI}head")
            name = _text(head) if head is not None else ""
            if head is not None and head.get("n"):
                name = f"{head.get('n')} {name}"
            for para in div.findall(f"{TEI}p"):
                raws.append(RawParagraph(name, 0, _text(para)))
    paragraphs = finalize_paragraphs(raws, min_chars=min_chars)
    if not paragraphs:
        raise GrobidError("GROBID returned no paragraphs")
    return paragraphs


class GrobidClient:
    def __init__(self, url: str, timeout: float = 120.0):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def parse(self, pdf_bytes: bytes) -> list[Paragraph]:
        try:
            resp = requests.post(f"{self.url}/api/processFulltextDocument", files={"input": pdf_bytes},
                                 data={"consolidateHeader": "0"}, timeout=self.timeout)
        except requests.RequestException as exc:
            raise GrobidError(str(exc)) from exc
        if resp.status_code != 200:
            raise GrobidError(f"GROBID HTTP {resp.status_code}")
        return tei_to_paragraphs(resp.text)
