"""REST API: upload a paper, get a verified card, ask cited questions.

    uvicorn papertrace.api.main:app --port 8000
"""

from __future__ import annotations

import os
import uuid
from collections import OrderedDict
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from papertrace import __version__
from papertrace.common.schema import Answer, Card, Paragraph
from papertrace.parsing.pdf_parser import PDFParseError, parse_document
from papertrace.pipeline import orchestrator as orch

MAX_UPLOAD_BYTES = int(os.environ.get("PAPERTRACE_MAX_UPLOAD_MB", "20")) * 1024 * 1024
MAX_PAPERS = 50
CONFIG_PATH = os.environ.get("PAPERTRACE_CONFIG", orch.DEFAULT_CONFIG)

app = FastAPI(title="PaperTrace", version=__version__,
              description="Verified, cited explanations of research papers.")


class PaperStore:
    """In-memory LRU store of parsed papers."""

    def __init__(self, capacity: int = MAX_PAPERS):
        self.capacity = capacity
        self.items: OrderedDict[str, dict] = OrderedDict()

    def add(self, paragraphs: list[Paragraph], filename: str) -> str:
        pid = uuid.uuid4().hex[:12]
        self.items[pid] = {"paragraphs": paragraphs, "filename": filename}
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return pid

    def get(self, pid: str) -> dict:
        if pid not in self.items:
            raise HTTPException(status_code=404, detail=f"unknown paper_id {pid!r}; upload it via POST /papers")
        self.items.move_to_end(pid)
        return self.items[pid]


STORE = PaperStore()


class PaperOut(BaseModel):
    paper_id: str
    filename: str
    n_paragraphs: int
    paragraphs: list[Paragraph]


class Choices(BaseModel):
    generator: Literal["auto", "fine_tuned", "zero_shot", "extractive"] | None = None
    retriever: Literal["m2", "bm25", "tfidf"] | None = None
    role_prior: bool | None = None
    verifier: Literal["m4", "lexical", "off"] | None = None


class CardRequest(Choices):
    paper_id: str


class AskRequest(Choices):
    paper_id: str
    question: str = Field(min_length=1, max_length=1000)


def _config(choices: Choices) -> dict:
    cfg = orch.load_pipeline_config(CONFIG_PATH)
    try:
        return orch.apply_choices(cfg, choices.generator, choices.retriever, choices.role_prior, choices.verifier)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _components(cfg: dict) -> orch.Components:
    try:
        return orch.get_components(cfg)
    except orch.ComponentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    cfg = orch.load_pipeline_config(CONFIG_PATH)
    try:
        comps = orch.get_components(cfg).describe()
        status = "ok"
    except orch.ComponentError as exc:
        comps, status = {"error": str(exc)}, "degraded"
    return {"status": status, "version": __version__, "components": comps, "papers_loaded": len(STORE.items)}


@app.post("/papers", response_model=PaperOut, status_code=201)
async def upload_paper(file: UploadFile = File(...)) -> PaperOut:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"PDF larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="file is not a PDF")
    try:
        paragraphs = parse_document(data)
    except PDFParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    cfg = orch.load_pipeline_config(CONFIG_PATH)
    comps = _components(cfg)
    if comps.role_predictor is not None:
        paragraphs = comps.role_predictor.predict(paragraphs)
    pid = STORE.add(paragraphs, file.filename or "upload.pdf")
    return PaperOut(paper_id=pid, filename=file.filename or "upload.pdf", n_paragraphs=len(paragraphs),
                    paragraphs=paragraphs)


@app.post("/card", response_model=Card)
def make_card(req: CardRequest) -> Card:
    paper = STORE.get(req.paper_id)
    cfg = _config(req)
    return orch.explain(paper["paragraphs"], cfg, components=_components(cfg))


@app.post("/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    paper = STORE.get(req.paper_id)
    cfg = _config(req)
    try:
        return orch.ask(req.question, paper["paragraphs"], cfg, components=_components(cfg))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
