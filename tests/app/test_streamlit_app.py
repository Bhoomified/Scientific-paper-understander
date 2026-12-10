import importlib.util
from pathlib import Path

import pytest

from papertrace.common.schema import Claim, Paragraph

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def app_module():
    spec = importlib.util.spec_from_file_location("streamlit_app", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_choices_from_labels(app_module):
    c = app_module.choices_from_labels("Extractive baseline", "BM25 baseline", False, "Off (no verification)")
    assert c == {"generator": "extractive", "retriever": "bm25", "role_prior": False, "verifier": "off"}


def test_claim_badge_and_paragraph_html(app_module):
    b = app_module.claim_badge(Claim(text="x", cites=["P1", "P2"], score=0.912, status="supported"))
    assert "verified" in b and "0.91" in b and "`P2`" in b
    assert "no citation" in app_module.claim_badge(Claim(text="x"))
    p = Paragraph(id="P3", section="Method", text="<b>a & b</b>", role_probs={"method": 0.8, "result": 0.2})
    h = app_module.paragraph_html(p, highlighted=True)
    assert "&lt;b&gt;a &amp; b&lt;/b&gt;" in h and "#c0392b" in h and "method 80%" in h
    assert app_module.ROLE_COLORS["method"] in h


def test_app_renders_without_running_models():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "PaperTrace"
    assert any("Generator" == r.label for r in at.sidebar.radio)


def test_evaluation_tables_in_report_order(app_module):
    names = ["data", "m4", "zzz_new", "m1", "ablation", "qasper"]
    ordered = app_module.ordered_tables([Path(f"{n}.md") for n in names])
    assert [p.stem for p in ordered] == ["m1", "qasper", "m4", "ablation", "data", "zzz_new"]


def test_card_json_includes_cited_paragraphs(app_module):
    import json

    from papertrace.common.schema import Card

    paras = [Paragraph(id="P1", text="TraceNet verifies claims."), Paragraph(id="P2", text="Unrelated text here.")]
    card = Card(tldr="t", fields={"method": [Claim(text="TraceNet verifies claims", cites=["P1"], status="supported")]},
                withheld=[Claim(text="x", cites=["P1"], status="withheld")])
    out = json.loads(app_module.card_json(card, paras))
    assert out["card"]["fields"]["method"][0]["cites"] == ["P1"]
    assert [p["id"] for p in out["cited_paragraphs"]] == ["P1"]
