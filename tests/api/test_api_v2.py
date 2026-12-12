import json

import pytest
from fastapi.testclient import TestClient

from papertrace.api import components as comps_mod
from papertrace.api import main as api
from papertrace.api.results import load_results, parse_markdown_table
from papertrace.common.config import load_config
from papertrace.pipeline import orchestrator as orch
from papertrace.pipeline.cache import ResultCache
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from papertrace.verification.baselines import LexicalOverlapVerifier
from tests.pipeline.test_levels import LevelStub

NO_OLLAMA = {"url": "http://localhost:11434", "reachable": False, "models": [], "reason": "Ollama is not running"}


@pytest.fixture()
def client(monkeypatch, tmp_path):
    gen = LevelStub()
    stub = orch.Components(Retriever(BM25Scorer()), gen, None, LexicalOverlapVerifier(0.7))
    monkeypatch.setattr(orch, "get_components", lambda cfg: stub)
    monkeypatch.setattr(api, "CACHE", ResultCache(tmp_path / "cache"))
    monkeypatch.setattr(comps_mod, "ollama_models", lambda timeout=2.0: NO_OLLAMA)
    api.STORE.items.clear()
    c = TestClient(api.app)
    c.generator = gen
    return c


def _upload(client, sample_pdf, prefix=""):
    with open(sample_pdf, "rb") as fh:
        r = client.post(f"{prefix}/papers", files={"file": ("paper.pdf", fh, "application/pdf")})
    assert r.status_code == 201, r.text
    return r.json()


def _events(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_upload_returns_metadata_pdf_and_map_under_api_prefix(client, sample_pdf):
    body = _upload(client, sample_pdf, "/api")
    assert body["title"] == "TraceNet: Verified Explanations of Papers" and body["has_pdf"]
    pid = body["paper_id"]
    assert client.get(f"/api/papers/{pid}").json()["n_paragraphs"] == body["n_paragraphs"]
    pdf = client.get(f"/api/papers/{pid}/pdf")
    assert pdf.status_code == 200 and pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    m = client.get(f"/papers/{pid}/map").json()
    assert [b["id"] for b in m["blocks"]] == [p["id"] for p in body["paragraphs"]]
    assert set(m["role_counts"]) == {"background", "objective", "method", "result", "other"}
    assert client.get("/api/papers/nope/map").status_code == 404


def test_explain_json_caches_and_switches_levels(client, sample_pdf):
    pid = _upload(client, sample_pdf)["paper_id"]
    req = {"paper_id": pid, "level": "summary", "components": {"verifier": "lexical"}}
    first = client.post("/api/explain", json=req).json()
    assert first["level"] == "summary" and first["summary"]["key_points"] and not first["meta"]["cached"]
    calls = len(client.generator.calls)
    second = client.post("/api/explain", json=req).json()
    assert second["meta"]["cached"] and len(client.generator.calls) == calls
    other_profile = client.post("/api/explain", json={**req, "profile": {"level": "beginner"}}).json()
    assert not other_profile["meta"]["cached"]
    deep = client.post("/api/explain", json={**req, "level": "deep"}).json()
    assert deep["deep"]["sections"] and deep["trust"]["verified"] > 0
    visual = client.post("/api/explain", json={**req, "level": "visual"}).json()
    assert [r["value"] for r in visual["visual"]["results_chart"]] == ["68.4", "61.2"]


def test_explain_streams_stage_events_then_result(client, sample_pdf):
    pid = _upload(client, sample_pdf)["paper_id"]
    r = client.post("/api/explain?stream=true", json={"paper_id": pid, "level": "summary"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r.text)
    stages = [d["stage"] for e, d in events if e == "stage" and d["status"] == "done"]
    assert stages == ["parse", "roles", "retrieve", "generate", "verify"]
    assert events[-1][0] == "result" and events[-1][1]["summary"]["tldr"]["status"] == "supported"


def test_explain_errors(client, sample_pdf, monkeypatch):
    assert client.post("/api/explain", json={"paper_id": "nope", "level": "summary"}).status_code == 404
    pid = _upload(client, sample_pdf)["paper_id"]
    assert client.post("/api/explain", json={"paper_id": pid, "level": "poem"}).status_code == 422
    bad = {"paper_id": pid, "level": "deep", "components": {"generator": "ollama"}}
    assert client.post("/api/explain", json=bad).status_code == 422  # no ollama model chosen
    from papertrace.generation.extractive import ExtractiveGenerator

    retriever = Retriever(BM25Scorer())
    extractive = orch.Components(retriever, ExtractiveGenerator(retriever), None, LexicalOverlapVerifier(0.5))
    monkeypatch.setattr(orch, "get_components", lambda cfg: extractive)
    r = client.post("/api/explain", json={"paper_id": pid, "level": "deep"})
    assert r.status_code == 409 and "LLM" in r.json()["detail"]
    streamed = _events(client.post("/api/explain?stream=true", json={"paper_id": pid, "level": "visual"}).text)
    assert streamed[-1] == ("error", {"status": 409, "detail": streamed[-1][1]["detail"]})

    def boom(cfg):
        raise orch.ComponentError("M2 checkpoint missing at checkpoints/m2_tiny: run `make train-tiny`")

    monkeypatch.setattr(orch, "get_components", boom)
    r = client.post("/api/explain", json={"paper_id": pid, "level": "summary"})
    assert r.status_code == 503 and "make train-tiny" in r.json()["detail"]


def test_upload_still_works_without_m1(client, sample_pdf, monkeypatch):
    def boom(cfg):
        raise orch.ComponentError("M1 checkpoint missing: run `make train-tiny`")

    monkeypatch.setattr(orch, "get_components", boom)
    body = _upload(client, sample_pdf)
    assert body["n_paragraphs"] > 3 and "roles unavailable" in body["notes"][0]


def test_components_report_missing_checkpoints_with_commands(client, tmp_path):
    cfg = load_config("configs/pipeline.yaml")
    for block in ("roles", "retriever", "verifier"):
        cfg[block]["checkpoint"] = str(tmp_path / f"missing_{block}")
    cfg["retriever"]["role_prior_path"] = str(tmp_path / "missing.json")
    info = comps_mod.describe_components(cfg, NO_OLLAMA)
    assert info["setup_required"]
    by = {o["value"]: o for o in info["retrievers"]}
    assert not by["m2"]["available"] and "make train-tiny" in by["m2"]["reason"] and by["bm25"]["available"]
    gens = {o["value"]: o for o in info["generators"]}
    assert gens["extractive"]["available"] and not gens["ollama"]["available"]
    assert not gens["fine_tuned"]["available"] and "adapter" in gens["fine_tuned"]["reason"]
    assert any("ollama pull qwen3:4b" in c for s in info["setup"] for c in s["commands"])
    best = next(p for p in info["presets"] if p["key"] == "best")["choices"]
    assert best == {"generator": "extractive", "ollama_model": None, "retriever": "bm25", "role_prior": False,
                    "verifier": "lexical"}
    with_ollama = comps_mod.describe_components(cfg, {**NO_OLLAMA, "reachable": True, "models": ["llama3", "qwen3:4b"],
                                                      "reason": ""})
    best = next(p for p in with_ollama["presets"] if p["key"] == "best")["choices"]
    assert best["generator"] == "ollama" and best["ollama_model"] == "qwen3:4b"
    compare = next(p for p in with_ollama["presets"] if p["key"] == "compare")
    assert compare["compare_with"]["verifier"] == "lexical"
    r = client.get("/api/components").json()
    assert {"generators", "retrievers", "verifiers", "presets", "setup", "setup_required"} <= set(r)


def test_ollama_models_endpoint_handles_a_missing_server(monkeypatch):
    import requests

    def refuse(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(comps_mod.requests, "get", refuse)
    out = comps_mod.ollama_models()
    assert out["reachable"] is False and out["models"] == [] and "not running" in out["reason"]

    class Tags:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "qwen3:4b"}, {"name": "llama3"}]}

    monkeypatch.setattr(comps_mod.requests, "get", lambda *a, **k: Tags())
    assert TestClient(api.app).get("/api/ollama/models").json()["models"] == ["llama3", "qwen3:4b"]


def test_ollama_choice_points_the_zero_shot_variant_at_ollama():
    cfg = orch.apply_choices(load_config("configs/pipeline.yaml"), generator="ollama", ollama_model="qwen3:4b",
                             ollama_url="http://host:11434/")
    variant = cfg["generator"]["variants"]["zero_shot"]
    assert cfg["generator"]["active"] == "zero_shot" and variant["backend"] == "openai_compat"
    assert variant["openai_compat"]["base_url"] == "http://host:11434/v1"
    assert variant["openai_compat"]["model"] == "qwen3:4b"


def test_results_endpoint_reads_generated_tables(client):
    table = parse_markdown_table("**Caption** text\n\n| Model | F1 |\n|---|---|\n| A | 0.5 |\n\nA note.\n")
    assert table == {"caption": "Caption text", "columns": ["Model", "F1"], "rows": [["A", "0.5"]],
                     "notes": ["A note."]}
    res = client.get("/api/results").json()
    assert [c["key"] for c in res["cards"]] == [c["key"] for c in load_results()["cards"]]
    for card in res["cards"]:
        assert card["table"]["rows"] and card["series"]
        assert all(set(s["values"]) <= {m["key"] for m in card["metrics"]} for s in card["series"])
    assert "Tiny CPU models" in res["label"]
    if res["figures"]:
        fig = client.get(f"/api/results/figures/{res['figures'][0]}")
        assert fig.status_code == 200 and fig.headers["content-type"] == "image/png"
    assert client.get("/api/results/figures/..%2Fpyproject.toml").status_code == 404


def test_samples_and_arxiv(client, monkeypatch):
    listed = client.get("/api/samples").json()["samples"]
    qasper = next(s for s in listed if s["id"] == "qasper")
    assert qasper["available"] and "creativecommons.org/licenses/by/" in qasper["license"]
    body = client.post("/api/samples/qasper").json()
    assert body["source"] == "sample" and body["title"].startswith("A Dataset of Information-Seeking")
    assert client.post("/api/samples/nope").status_code == 404

    pdf = (api.SAMPLES_DIR / "2105.03011.pdf").read_bytes()

    class Resp:
        status_code, content = 200, pdf

    seen = []
    monkeypatch.setattr(api.requests, "get", lambda url, timeout: seen.append(url) or Resp())
    r = client.post("/api/papers/arxiv", json={"arxiv_id": "https://arxiv.org/abs/2105.03011v1"})
    assert r.status_code == 201 and seen == ["https://arxiv.org/pdf/2105.03011v1"]
    assert r.json()["title"].startswith("A Dataset")
    assert client.post("/api/papers/arxiv", json={"arxiv_id": "rm -rf /"}).status_code == 422

    def offline(url, timeout):
        raise api.requests.ConnectionError("offline")

    monkeypatch.setattr(api.requests, "get", offline)
    assert client.post("/api/papers/arxiv", json={"arxiv_id": "2105.03011"}).status_code == 502


def test_built_web_app_is_served_with_spa_fallback(tmp_path):
    from fastapi import FastAPI

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    original = api.app
    try:
        api.app = FastAPI()
        api.app.include_router(api.router, prefix="/api")
        assert api.mount_web(dist)
        c = TestClient(api.app)
        assert c.get("/").text == "<html>app</html>"
        assert c.get("/paper/abc").text == "<html>app</html>"
        assert c.get("/assets/app.js").text == "console.log(1)"
        assert c.get("/api/nothing-here").status_code == 404
        assert c.get("/api/profiles").json()["default"] == "our_course"
    finally:
        api.app = original
    assert not api.mount_web(tmp_path / "missing")


def test_explain_runs_without_any_checkpoint_using_baselines(monkeypatch, tmp_path, sample_pdf):
    """With no checkpoints (a fresh clone, or CI) the extractive baseline, BM25 and the lexical verifier still
    explain a paper: M1 is switched off instead of failing the request."""
    cfg = load_config(api.CONFIG_PATH)
    for block in ("roles", "retriever", "verifier"):
        cfg[block]["checkpoint"] = str(tmp_path / f"missing_{block}")
    cfg["retriever"]["role_prior_path"] = str(tmp_path / "missing.json")
    cfg["verifier"]["lexical_threshold_path"] = str(tmp_path / "missing_threshold.json")
    monkeypatch.setattr(orch, "load_pipeline_config", lambda path=None: json.loads(json.dumps(cfg)))
    monkeypatch.setattr(api, "CACHE", ResultCache(tmp_path / "cache"))
    api.STORE.items.clear()
    client = TestClient(api.app)
    pid = _upload(client, sample_pdf)["paper_id"]
    body = {"paper_id": pid, "level": "summary", "components": {
        "generator": "extractive", "retriever": "bm25", "role_prior": True, "verifier": "lexical"}}
    r = client.post("/explain", json=body)
    assert r.status_code == 200, r.text
    result = r.json()
    assert result["summary"]["tldr"]["cites"]
    assert "role prior disabled because M1 roles are off" in result["meta"]["notes"]
    body["components"]["retriever"] = "m2"
    r = client.post("/explain", json=body)
    assert r.status_code == 503 and "make train-tiny" in r.json()["detail"]


def test_page_urls_that_match_api_routes_serve_the_app_to_browsers(tmp_path):
    from fastapi import FastAPI

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>app</html>")
    original = api.app
    try:
        api.app = FastAPI()
        api.app.include_router(api.router)
        api.app.include_router(api.router, prefix="/api")
        assert api.mount_web(dist)
        c = TestClient(api.app)
        html = {"Accept": "text/html,application/xhtml+xml"}
        # /review/m1 is both a page of the web app and an API route mounted at "/".
        assert c.get("/review/m1", headers=html).text == "<html>app</html>"
        assert c.get("/review/m1").headers["content-type"].startswith("application/json")
        assert c.get("/api/review/m1", headers=html).headers["content-type"].startswith("application/json")
        assert "swagger" in c.get("/docs", headers=html).text.lower()
    finally:
        api.app = original
