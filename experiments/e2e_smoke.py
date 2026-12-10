"""End-to-end smoke test on 3 PDFs: extractive generator + tiny M1/M2/M4, latency per stage.

Open-access arXiv PDFs are downloaded when reachable; otherwise PDFs are rendered with PyMuPDF from
the full text of three SciTLDR test papers (real paper text, synthetic layout) and labelled as such.
"""

from __future__ import annotations

import requests

from experiments._util import results_dir
from papertrace.common.io import read_jsonl, write_csv, write_json
from papertrace.common.logging import get_logger
from papertrace.common.text import normalize_text
from papertrace.parsing.pdf_parser import write_pdf
from papertrace.pipeline.orchestrator import apply_choices, build_components, explain, load_pipeline_config

log = get_logger("e2e_smoke")

ARXIV = ["https://arxiv.org/pdf/1706.03762", "https://arxiv.org/pdf/1810.04805", "https://arxiv.org/pdf/2004.10964"]


def fetch_arxiv(dest_dir) -> list:
    out = []
    for url in ARXIV:
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200 and r.content.startswith(b"%PDF"):
                p = dest_dir / (url.rsplit("/", 1)[1] + ".pdf")
                p.write_bytes(r.content)
                out.append((p, "arxiv", url))
        except requests.RequestException as exc:
            log.warning("arXiv PDF %s unreachable (%s); falling back to rendered PDFs", url, exc)
    return out


def synth_pdfs(dest_dir, n: int = 3, path: str = "data/raw/scitldr/FullText/test.jsonl") -> list:
    """Abstract + body sentences of SciTLDR test papers, grouped into headed sections of 5-sentence paragraphs."""
    abstracts = {r["paper_id"]: len(r["source"]) for r in read_jsonl("data/raw/scitldr/A/test.jsonl")}
    out = []
    for r in read_jsonl(path, limit=40):
        if len(out) >= n:
            break
        sents = [normalize_text(s) for s in r["source"] if s.strip()]
        n_abs = abstracts.get(r["paper_id"], 6)
        if len(sents) < 60:
            continue
        body = sents[n_abs:n_abs + 150]
        sections = [("Abstract", [" ".join(sents[:n_abs])])]
        for i in range(0, len(body), 25):
            chunk = body[i:i + 25]
            sections.append((f"{i // 25 + 1} Section", [" ".join(chunk[j:j + 5]) for j in range(0, len(chunk), 5)]))
        p = write_pdf(dest_dir / f"{r['paper_id']}.pdf", r.get("title") or r["paper_id"], sections)
        out.append((p, "synthetic layout from SciTLDR-FullText test text", r["paper_id"]))
    return out


def run(config: str = "configs/pipeline.yaml") -> list[dict]:
    pdf_dir = results_dir("raw/e2e_pdfs")
    pdfs = fetch_arxiv(pdf_dir)
    source_note = "arXiv" if len(pdfs) == 3 else "arXiv unreachable from this environment; synthetic PDFs used"
    if len(pdfs) < 3:
        pdfs = synth_pdfs(pdf_dir)
    cfg = apply_choices(load_pipeline_config(config), generator="extractive", retriever="m2", role_prior=True,
                        verifier="m4")
    comps = build_components(cfg)
    rows = []
    for path, origin, ident in pdfs:
        card = explain(path, cfg, components=comps)
        lat = card.meta["latency_ms"]
        claims = [c for cl in card.fields.values() for c in cl]
        rows.append({"paper": ident, "origin": origin, "n_paragraphs": card.meta["n_paragraphs"],
                     "claims_shown": len(claims), "claims_supported": sum(c.status == "supported" for c in claims),
                     "claims_withheld": len(card.withheld), "tldr_verified": card.tldr_verified,
                     **{f"ms_{k}": v for k, v in lat.items()}})
        write_json(results_dir("e2e_cards") / f"{ident}.json", card.model_dump())
    write_csv(results_dir() / "e2e_smoke.csv", rows)
    write_json(results_dir() / "e2e_meta.json", {"source": source_note, "components": comps.describe(),
                                                 "notes": comps.notes})
    return rows
