"""PaperTrace demo: upload a paper, read a verified card, inspect the evidence behind each claim.

    make app            # streamlit run app/streamlit_app.py

The app runs the real pipeline in-process (or through the FastAPI service when PAPERTRACE_API_URL is
set). With no generative backend configured it shows the extractive baseline and says so.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from papertrace.common.schema import CARD_FIELDS, Card, Claim, Paragraph  # noqa: E402

ROLE_COLORS = {"background": "#e8eef7", "objective": "#fdf1d6", "method": "#e3f2e1", "result": "#f6e1e6",
               "other": "#eeeeee"}
GENERATOR_CHOICES = {"Extractive baseline": "extractive", "Auto (LLM server if configured)": "auto",
                     "Zero-shot Qwen3-4B (OpenAI-compatible server)": "zero_shot",
                     "Fine-tuned M3 (Qwen3-4B + LoRA)": "fine_tuned"}
RETRIEVER_CHOICES = {"M2 dense retriever": "m2", "BM25 baseline": "bm25"}
VERIFIER_CHOICES = {"M4 verifier": "m4", "Lexical-overlap baseline": "lexical", "Off (no verification)": "off"}
STATUS_BADGE = {"supported": "✅ verified", "rewritten": "✏️ verified after rewrite", "unverified": "⚪ not checked",
                "withheld": "⛔ could not verify", "error": "⚠️ error"}
FIELD_TITLES = {"objective": "Objective", "method": "Method", "setup": "Setup", "results": "Results",
                "claims": "Claims", "stated_limitations": "Stated limitations"}


def choices_from_labels(generator: str, retriever: str, role_prior: bool, verifier: str) -> dict:
    """Translate sidebar labels into pipeline choices (``orchestrator.apply_choices`` keywords)."""
    return {"generator": GENERATOR_CHOICES[generator], "retriever": RETRIEVER_CHOICES[retriever],
            "role_prior": bool(role_prior), "verifier": VERIFIER_CHOICES[verifier]}


def claim_badge(claim: Claim) -> str:
    badge = STATUS_BADGE.get(claim.status, claim.status)
    score = f" · score {claim.score:.2f}" if claim.score is not None else ""
    cites = " ".join(f"`{c}`" for c in claim.cites) or "_no citation_"
    return f"{badge}{score} · {cites}"


def paragraph_html(p: Paragraph, highlighted: bool) -> str:
    """A paragraph tinted by its M1 role; cited paragraphs get a bold outline."""
    role = p.role or "other"
    color = ROLE_COLORS.get(role, "#ffffff") if p.role_probs else "#ffffff"
    border = "3px solid #c0392b" if highlighted else "1px solid #dddddd"
    conf = f" {p.role_probs[role]:.0%}" if p.role_probs else ""
    meta = html.escape(f"{p.id} · {p.section or 'no section'} · p.{p.page} · {role if p.role_probs else 'no role'}{conf}")
    return (f'<div style="background:{color};border:{border};border-radius:6px;padding:8px 10px;margin:6px 0">'
            f'<div style="font-size:0.75em;color:#555">{meta}</div>{html.escape(p.text)}</div>')


def role_legend_html() -> str:
    return " ".join(f'<span style="background:{c};padding:2px 8px;border-radius:4px;margin-right:4px">{r}</span>'
                    for r, c in ROLE_COLORS.items())


def sample_pdfs() -> dict[str, Path]:
    """Bundled sample (written on first use) plus any PDFs produced by the end-to-end experiment."""
    from papertrace.parsing.pdf_parser import write_pdf

    samples = {}
    own = ROOT / "results" / "raw" / "app_sample.pdf"
    if not own.exists():
        write_pdf(own, "TraceNet: Verified Explanations of Papers (demo text written for PaperTrace)", SAMPLE_TEXT)
    samples["Demo paper (TraceNet, short)"] = own
    for p in sorted((ROOT / "results" / "raw" / "e2e_pdfs").glob("*.pdf")):
        samples[f"End-to-end test paper {p.stem}"] = p
    return samples


SAMPLE_TEXT = [
    ("Abstract", ["Students increasingly read research papers through generated summaries, but cannot tell which "
                  "statements the paper supports. We present TraceNet, which links every generated claim to the "
                  "paragraphs that support it and withholds claims it cannot verify."]),
    ("1 Introduction", ["Generated summaries of papers often contain statements that are not supported by the "
                        "paper. Our objective is an explanation whose every claim has been checked against the "
                        "cited paragraphs before a reader sees it."]),
    ("2 Method", ["TraceNet retrieves evidence paragraphs with a dense bi-encoder and a rhetorical-role prior. "
                  "A generator writes claims with paragraph citations, and a cross-encoder verifier scores each "
                  "claim against the paragraphs it cites.",
                  "Claims that fail verification are rewritten once with feedback; claims that fail again are "
                  "withheld and listed separately."]),
    ("3 Experimental setup", ["We evaluate retrieval on QASPER and verification on SciFact and on synthetic "
                              "errors built from training papers, using recall at k and balanced accuracy."]),
    ("4 Results", ["In this illustrative demo text, the role prior raises Recall@10 and the verifier rejects "
                   "claims with changed numbers or negations."]),
    ("5 Limitations", ["The demo text is written for illustration only and reports no real measurements. The "
                       "verifier cannot read tables or figures."]),
]


def _parse(data: bytes) -> list[Paragraph]:
    from papertrace.parsing.pdf_parser import parse_document

    return parse_document(data)


def run_pipeline(data: bytes, choices: dict) -> tuple[Card, list[Paragraph]]:
    """In-process pipeline (default) or the FastAPI service when PAPERTRACE_API_URL is set."""
    api = os.environ.get("PAPERTRACE_API_URL")
    if api:
        import requests

        up = requests.post(f"{api}/papers", files={"file": ("paper.pdf", data, "application/pdf")}, timeout=300)
        up.raise_for_status()
        body = up.json()
        card = requests.post(f"{api}/card", json={"paper_id": body["paper_id"], **choices}, timeout=900)
        card.raise_for_status()
        return Card.model_validate(card.json()), [Paragraph.model_validate(p) for p in body["paragraphs"]]
    from papertrace.pipeline import orchestrator as orch

    cfg = orch.apply_choices(orch.load_pipeline_config(), **choices)
    comps = orch.get_components(cfg)
    paragraphs = _parse(data)
    if comps.role_predictor is not None:
        paragraphs = comps.role_predictor.predict(paragraphs)
    return orch.explain(paragraphs, cfg, components=comps), paragraphs


def card_json(card: Card, paragraphs: list[Paragraph]) -> str:
    """The card plus every cited paragraph, so an annotator can judge each claim offline."""
    cited = {c for claims in card.fields.values() for cl in claims for c in cl.cites}
    cited |= {c for cl in card.withheld for c in cl.cites}
    return json.dumps({"card": json.loads(card.model_dump_json()),
                       "cited_paragraphs": [p.model_dump() for p in paragraphs if p.id in cited]}, indent=2)


def render_card(card: Card, paragraphs: list[Paragraph]) -> None:
    comps = card.meta.get("components", {})
    for note in card.meta.get("notes", []):
        st.info(note)
    if card.meta.get("error"):
        st.error(card.meta["error"])
    st.caption(f"Generator: {comps.get('generator')} · Retriever: {comps.get('retriever')} · "
               f"Verifier: {comps.get('verifier')} · Roles: {comps.get('roles')}")
    tl_badge = {True: "✅ verified", False: "⛔ not verified", None: "⚪ not checked"}[card.tldr_verified]
    st.subheader("TL;DR")
    st.markdown(f"**{card.tldr or '(none)'}**  \n{tl_badge}"
                + (f" · score {card.tldr_score:.2f}" if card.tldr_score is not None else ""))
    selected = st.session_state.get("selected_claim")
    for f in CARD_FIELDS:
        claims = card.fields.get(f, [])
        st.markdown(f"#### {FIELD_TITLES[f]}")
        if not claims:
            st.markdown("_Nothing shown for this field._")
        for i, c in enumerate(claims):
            cols = st.columns([5, 1])
            cols[0].markdown(f"{c.text}  \n<small>{claim_badge(c)}</small>", unsafe_allow_html=True)
            if c.status == "rewritten" and c.original_text:
                cols[0].caption(f"Original: {c.original_text}")
            if cols[1].button("Evidence", key=f"ev-{f}-{i}"):
                st.session_state["selected_claim"] = (f, i)
                selected = (f, i)
    if card.withheld:
        st.markdown("#### Could not verify")
        for c in card.withheld:
            st.markdown(f'<div style="color:#777">⛔ {html.escape(c.text)} '
                        f'<small>({FIELD_TITLES.get(c.field or "", c.field)}; '
                        f'score {c.score if c.score is None else round(c.score, 2)})</small></div>',
                        unsafe_allow_html=True)
    st.download_button("Download card (JSON)", card_json(card, paragraphs), file_name="papertrace_card.json",
                       mime="application/json")
    st.divider()
    st.subheader("Paper text")
    st.markdown(role_legend_html(), unsafe_allow_html=True)
    cited: set[str] = set()
    if selected and selected[0] in card.fields and selected[1] < len(card.fields[selected[0]]):
        claim = card.fields[selected[0]][selected[1]]
        cited = set(claim.cites)
        st.markdown(f"Showing evidence for: _{html.escape(claim.text)}_")
    only = st.checkbox("Show only cited paragraphs", value=bool(cited))
    for p in paragraphs:
        if only and cited and p.id not in cited:
            continue
        st.markdown(paragraph_html(p, p.id in cited), unsafe_allow_html=True)


TABLE_ORDER = ["m1", "m2", "qasper", "m4", "m3", "e2e", "ablation", "stats", "data"]


def ordered_tables(paths: list[Path]) -> list[Path]:
    """Main results first (in report order); unknown tables keep alphabetical order at the end."""
    rank = {name: i for i, name in enumerate(TABLE_ORDER)}
    return sorted(paths, key=lambda p: (rank.get(p.stem, len(rank)), p.stem))


def render_evaluation() -> None:
    tables = ordered_tables(list((ROOT / "results" / "tables").glob("*.md")))
    figures = sorted((ROOT / "results" / "figures").glob("*.png"))
    if not tables and not figures:
        st.info("No results yet: run `make experiments-tiny` and `make figures`.")
        return
    for t in tables:
        st.markdown(t.read_text())
    for f in figures:
        st.image(str(f), caption=f.stem)


def main() -> None:
    st.set_page_config(page_title="PaperTrace", layout="wide")
    st.title("PaperTrace")
    st.caption("Explanations of research papers in which every shown claim cites the paper and passed a verifier.")
    with st.sidebar:
        st.header("Components")
        gen = st.radio("Generator", list(GENERATOR_CHOICES))
        ret = st.radio("Retriever", list(RETRIEVER_CHOICES))
        prior = st.checkbox("Role prior (M1)", value=True)
        ver = st.radio("Verifier", list(VERIFIER_CHOICES))
        if os.environ.get("PAPERTRACE_API_URL"):
            st.caption(f"Using API at {os.environ['PAPERTRACE_API_URL']}")
    choices = choices_from_labels(gen, ret, prior, ver)
    explain_tab, eval_tab = st.tabs(["Explain a paper", "Evaluation"])
    with explain_tab:
        upload = st.file_uploader("Upload a PDF", type=["pdf"])
        samples = sample_pdfs()
        sample = st.selectbox("...or pick a sample", ["(none)", *samples])
        data = upload.getvalue() if upload else (samples[sample].read_bytes() if sample in samples else None)
        if data and st.button("Explain", type="primary"):
            key = hashlib.sha1(data).hexdigest() + str(sorted(choices.items()))
            try:
                with st.spinner("Parsing, retrieving, generating and verifying..."):
                    st.session_state["result"] = (key, *run_pipeline(data, choices))
                    st.session_state.pop("selected_claim", None)
            except Exception as exc:  # show component errors (e.g. untrained checkpoints) to the user
                st.error(f"{type(exc).__name__}: {exc}")
        if "result" in st.session_state:
            _, card, paragraphs = st.session_state["result"]
            render_card(card, paragraphs)
    with eval_tab:
        render_evaluation()


if __name__ == "__main__":
    main()
