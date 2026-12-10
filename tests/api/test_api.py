import pytest
from fastapi.testclient import TestClient

from papertrace.api import main as api
from papertrace.pipeline import orchestrator as orch
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever
from papertrace.verification.baselines import LexicalOverlapVerifier
from tests.pipeline.test_orchestrator import StubGenerator


@pytest.fixture()
def client(monkeypatch):
    stub = orch.Components(Retriever(BM25Scorer()), StubGenerator(), None, LexicalOverlapVerifier(0.7))
    monkeypatch.setattr(orch, "get_components", lambda cfg: stub)
    api.STORE.items.clear()
    return TestClient(api.app)


def _upload(client, sample_pdf):
    with open(sample_pdf, "rb") as fh:
        return client.post("/papers", files={"file": ("paper.pdf", fh, "application/pdf")})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_upload_card_and_ask(client, sample_pdf):
    r = _upload(client, sample_pdf)
    assert r.status_code == 201
    body = r.json()
    assert body["n_paragraphs"] == len(body["paragraphs"]) > 3
    pid = body["paper_id"]
    card = client.post("/card", json={"paper_id": pid, "verifier": "lexical"}).json()
    assert card["fields"]["method"][0]["status"] == "supported"
    assert card["withheld"][0]["text"] == "Still unsupported nonsense"
    ans = client.post("/ask", json={"paper_id": pid, "question": "What balanced accuracy?"}).json()
    assert ans["cites"] == ["P6"]


def test_errors(client, sample_pdf, monkeypatch):
    assert client.post("/card", json={"paper_id": "nope"}).status_code == 404
    assert client.post("/papers", files={"file": ("x.pdf", b"hello", "application/pdf")}).status_code == 415
    assert client.post("/papers", files={"file": ("x.pdf", b"%PDF-1.4 broken", "application/pdf")}).status_code == 422
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    assert _upload(client, sample_pdf).status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10**8)
    pid = _upload(client, sample_pdf).json()["paper_id"]
    assert client.post("/card", json={"paper_id": pid, "verifier": "gpt"}).status_code == 422
    assert client.post("/ask", json={"paper_id": pid, "question": ""}).status_code == 422


def test_missing_component_is_503(client, sample_pdf, monkeypatch):
    pid = _upload(client, sample_pdf).json()["paper_id"]

    def boom(cfg):
        raise orch.ComponentError("M2 checkpoint missing: run `make train-tiny`")

    monkeypatch.setattr(orch, "get_components", boom)
    r = client.post("/card", json={"paper_id": pid})
    assert r.status_code == 503 and "train-tiny" in r.json()["detail"]
    assert client.get("/health").json()["status"] == "degraded"
