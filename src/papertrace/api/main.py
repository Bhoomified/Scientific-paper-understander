"""REST API: upload a paper, write verified explanations at three levels, ask cited questions.

    uvicorn papertrace.api.main:app --port 8000

Every route is served at ``/`` and under ``/api`` (the web app uses ``/api``). When ``web/dist`` exists (``make
web-build``), the built web app is served at ``/`` too.
"""

from __future__ import annotations

import json
import os
import queue
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import requests
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from papertrace import __version__
from papertrace.api.components import describe_components, ollama_models
from papertrace.api.results import RESULTS_DIR, load_results
from papertrace.api.review import M1Review, load_m1_review
from papertrace.common.config import PROJECT_ROOT, resolve_path
from papertrace.common.logging import get_logger
from papertrace.common.schema import Answer, Card, LevelResult, PaperMap, Paragraph
from papertrace.common.text import split_sentences
from papertrace.generation.profile import PRESET_LABELS, PRESETS, TOPICS, ReaderProfile
from papertrace.parsing.pdf_parser import PDFParseError, extract_metadata, parse_document
from papertrace.pipeline import orchestrator as orch
from papertrace.pipeline.cache import ResultCache, cache_key, paper_hash
from papertrace.pipeline.levels import STAGES, LevelUnavailable, explain_level, paper_map

log = get_logger(__name__)
MAX_UPLOAD_BYTES = int(os.environ.get("PAPERTRACE_MAX_UPLOAD_MB", "20")) * 1024 * 1024
MAX_PAPERS = 50
CONFIG_PATH = os.environ.get("PAPERTRACE_CONFIG", orch.DEFAULT_CONFIG)
SAMPLES_DIR = PROJECT_ROOT / "samples"
WEB_DIST = Path(os.environ.get("PAPERTRACE_WEB_DIST", PROJECT_ROOT / "web" / "dist"))
ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5}|[a-z][a-z.-]+/\d{7})(v\d+)?$", re.I)
ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?/?$", re.I)

app = FastAPI(title="PaperTrace", version=__version__,
              description="Verified, cited explanations of research papers at three levels.")
router = APIRouter()
CACHE = ResultCache()


class PaperStore:
    """In-memory LRU store of parsed papers (with their PDF bytes for the viewer)."""

    def __init__(self, capacity: int = MAX_PAPERS):
        self.capacity = capacity
        self.items: OrderedDict[str, dict] = OrderedDict()

    def add(self, paragraphs: list[Paragraph], filename: str, pdf: bytes | None = None, title: str = "",
            authors: str = "", notes: list[str] | None = None, source: str = "upload") -> str:
        pid = uuid.uuid4().hex[:12]
        self.items[pid] = {"paragraphs": paragraphs, "filename": filename, "pdf": pdf, "title": title,
                           "authors": authors, "notes": notes or [], "source": source,
                           "hash": paper_hash(pdf if pdf else paragraphs)}
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return pid

    def get(self, pid: str) -> dict:
        if pid not in self.items:
            raise HTTPException(status_code=404, detail=f"unknown paper_id {pid!r}; upload it via POST /papers")
        self.items.move_to_end(pid)
        return self.items[pid]


STORE = PaperStore()


# ---------------------------------------------------------------- request / response models
class PaperOut(BaseModel):
    paper_id: str
    filename: str
    title: str = ""
    authors: str = ""
    source: str = "upload"
    has_pdf: bool = False
    n_paragraphs: int
    paragraphs: list[Paragraph]
    notes: list[str] = Field(default_factory=list)


class Choices(BaseModel):
    generator: Literal["auto", "fine_tuned", "zero_shot", "extractive", "ollama"] | None = None
    ollama_model: str | None = Field(default=None, max_length=200)
    retriever: Literal["m2", "bm25", "tfidf"] | None = None
    role_prior: bool | None = None
    verifier: Literal["m4", "lexical", "off"] | None = None


class CardRequest(Choices):
    paper_id: str


class AskRequest(Choices):
    paper_id: str
    question: str = Field(min_length=1, max_length=1000)


class ExplainRequest(BaseModel):
    paper_id: str
    level: Literal["summary", "deep", "visual"]
    profile: ReaderProfile = Field(default_factory=lambda: PRESETS["our_course"].model_copy())
    components: Choices = Field(default_factory=Choices)
    refresh: bool = False


MAX_ROLE_SENTENCES = 40


class RolePredictRequest(BaseModel):
    """Sentences of one abstract or paragraph (they are classified together, as context), or a text to split."""

    sentences: list[str] | None = Field(default=None, max_length=MAX_ROLE_SENTENCES)
    text: str | None = Field(default=None, max_length=8000)


class RolePrediction(BaseModel):
    sentence: str
    label: str
    probs: dict[str, float]


class RolePredictResponse(BaseModel):
    labels: list[str]
    predictions: list[RolePrediction]
    checkpoint: str
    note: str = "live prediction of the trained M1 checkpoint"


class ArxivRequest(BaseModel):
    arxiv_id: str = Field(min_length=4, max_length=200)


# ---------------------------------------------------------------- helpers
def _config(choices: Choices) -> dict:
    cfg = orch.load_pipeline_config(CONFIG_PATH)
    try:
        cfg = orch.apply_choices(cfg, choices.generator, choices.retriever, choices.role_prior, choices.verifier,
                                 ollama_model=choices.ollama_model)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    roles = cfg.get("roles", {})
    if roles.get("enabled", True) and not (resolve_path(roles["checkpoint"]) / "model.pt").exists():
        # Without M1 the paper still has no roles: run without them (the role prior is then switched off with a
        # note) instead of refusing every request. BM25, the lexical verifier and the extractive baseline need
        # no checkpoint at all.
        cfg["roles"] = {**roles, "enabled": False}
    return cfg


def _components(cfg: dict) -> orch.Components:
    try:
        return orch.get_components(cfg)
    except orch.ComponentError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _paper_out(pid: str) -> PaperOut:
    p = STORE.get(pid)
    return PaperOut(paper_id=pid, filename=p["filename"], title=p["title"], authors=p["authors"], source=p["source"],
                    has_pdf=p["pdf"] is not None, n_paragraphs=len(p["paragraphs"]), paragraphs=p["paragraphs"],
                    notes=p["notes"])


def _ingest_pdf(data: bytes, filename: str, source: str = "upload", title: str = "", authors: str = "") -> PaperOut:
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"PDF larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="file is not a PDF")
    try:
        paragraphs = parse_document(data)
        meta = extract_metadata(data)
    except PDFParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    notes = []
    try:  # roles colour the paper map and feed the role prior; without M1 the paper still loads
        comps = orch.get_components(orch.load_pipeline_config(CONFIG_PATH))
        if comps.role_predictor is not None:
            paragraphs = comps.role_predictor.predict(paragraphs)
    except orch.ComponentError as exc:
        notes.append(f"paragraph roles unavailable: {exc}")
    pid = STORE.add(paragraphs, filename, data, title or meta["title"], authors or meta["authors"], notes, source)
    return _paper_out(pid)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _run_explain(req: ExplainRequest, progress) -> LevelResult:
    paper = STORE.get(req.paper_id)
    cfg = _config(req.components)
    comps = _components(cfg)
    key = cache_key(paper["hash"], req.level, req.profile.key(),
                    {"choices": req.components.model_dump(), "components": comps.describe(),
                     "rewrite": cfg.get("rewrite", {}), "k": cfg["retriever"].get("k")})
    if not req.refresh and (hit := CACHE.get(key)) is not None:
        for stage in STAGES:
            progress(stage, "done", "cached")
        hit.meta["cached"] = True
        return hit
    try:
        result = explain_level(paper["paragraphs"], req.level, req.profile, cfg, comps, title=paper["title"],
                               progress=progress)
    except LevelUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result.meta["cached"] = False
    CACHE.put(key, result)
    return result


# ---------------------------------------------------------------- routes
@router.get("/health")
def health() -> dict:
    cfg = orch.load_pipeline_config(CONFIG_PATH)
    try:
        comps = orch.get_components(cfg).describe()
        status = "ok"
    except orch.ComponentError as exc:
        comps, status = {"error": str(exc)}, "degraded"
    return {"status": status, "version": __version__, "components": comps, "papers_loaded": len(STORE.items)}


@router.get("/components")
def components() -> dict:
    """Available generators, retrievers and verifiers (with reasons when not), presets and setup steps."""
    return describe_components(orch.load_pipeline_config(CONFIG_PATH))


@router.get("/ollama/models")
def list_ollama_models() -> dict:
    return ollama_models()


@router.get("/profiles")
def profiles() -> dict:
    return {"topics": [{"value": k, "label": v} for k, v in TOPICS.items()],
            "presets": [{"key": k, "label": PRESET_LABELS[k], "profile": p.model_dump()} for k, p in PRESETS.items()],
            "default": "our_course"}


@router.get("/results")
def results() -> dict:
    """Evaluation tables and chart series from results/ (tiny CPU runs)."""
    return load_results()


@router.get("/review/m1", response_model=M1Review)
def review_m1() -> M1Review:
    """Everything the M1 review page shows, parsed from results/, configs/ and the CSAbstruct files."""
    roles_cfg = orch.load_pipeline_config(CONFIG_PATH).get("roles", {})
    return load_m1_review(checkpoint=roles_cfg.get("checkpoint", "checkpoints/m1_tiny"))


_ROLE_PREDICTORS: dict[str, object] = {}


def _role_predictor():
    roles_cfg = orch.load_pipeline_config(CONFIG_PATH).get("roles", {})
    path = resolve_path(roles_cfg.get("checkpoint", "checkpoints/m1_tiny"))
    if not (path / "model.pt").is_file():
        raise HTTPException(status_code=503, detail=f"Model not loaded: no M1 checkpoint at {path}. "
                                                    "Run `make train-tiny` to create it.")
    key = str(path)
    if key not in _ROLE_PREDICTORS:
        from papertrace.roles.predict import RolePredictor

        _ROLE_PREDICTORS[key] = RolePredictor.load(path)
    return _ROLE_PREDICTORS[key], path


@router.post("/roles/predict", response_model=RolePredictResponse)
def roles_predict(req: RolePredictRequest) -> RolePredictResponse:
    """Role probabilities for each sentence from the trained M1 checkpoint (never a stored or invented answer)."""
    sentences = [s.strip() for s in (req.sentences or []) if s and s.strip()]
    if not sentences and req.text:
        sentences = split_sentences(req.text)
    if not sentences:
        raise HTTPException(status_code=422, detail="give at least one sentence (sentences or text)")
    if len(sentences) > MAX_ROLE_SENTENCES:
        raise HTTPException(status_code=422, detail=f"at most {MAX_ROLE_SENTENCES} sentences per request")
    if any(len(s) > 2000 for s in sentences):
        raise HTTPException(status_code=422, detail="each sentence must be at most 2000 characters")
    predictor, path = _role_predictor()
    probs = predictor.predict_sentences([sentences])[0]
    labels = list(predictor.labels)
    preds = []
    for sent, row in zip(sentences, probs, strict=True):
        p = {lab: float(v) for lab, v in zip(labels, row, strict=True)}
        preds.append(RolePrediction(sentence=sent, label=max(p, key=p.get), probs=p))
    try:
        shown = str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        shown = str(path)
    return RolePredictResponse(labels=labels, predictions=preds, checkpoint=shown)


@router.get("/results/figures/{name}")
def result_figure(name: str) -> FileResponse:
    path = (RESULTS_DIR / "figures" / name).resolve()
    if path.parent != (RESULTS_DIR / "figures").resolve() or path.suffix != ".png" or not path.is_file():
        raise HTTPException(status_code=404, detail="no such figure")
    return FileResponse(path, media_type="image/png")


@router.get("/samples")
def samples() -> dict:
    manifest_path = SAMPLES_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {"samples": []}
    out = [{**{k: s[k] for k in ("id", "arxiv_id", "title", "authors", "venue", "license")},
            "available": (SAMPLES_DIR / s["file"]).is_file()} for s in manifest["samples"]]
    return {"samples": out, "download_command": "make samples"}


@router.post("/samples/{sample_id}", response_model=PaperOut, status_code=201)
def load_sample(sample_id: str) -> PaperOut:
    manifest = json.loads((SAMPLES_DIR / "manifest.json").read_text())
    entry = next((s for s in manifest["samples"] if s["id"] == sample_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"unknown sample {sample_id!r}")
    path = SAMPLES_DIR / entry["file"]
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"sample {sample_id!r} not downloaded: run `make samples`")
    return _ingest_pdf(path.read_bytes(), entry["file"], "sample", entry["title"], entry["authors"])


@router.post("/papers", response_model=PaperOut, status_code=201)
async def upload_paper(file: UploadFile = File(...)) -> PaperOut:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    return _ingest_pdf(data, file.filename or "upload.pdf")


@router.post("/papers/arxiv", response_model=PaperOut, status_code=201)
def paper_from_arxiv(req: ArxivRequest) -> PaperOut:
    raw = req.arxiv_id.strip()
    m = ARXIV_URL.search(raw)
    arxiv_id = m.group(1) if m else raw.removeprefix("arXiv:").removeprefix("arxiv:")
    if not ARXIV_ID.match(arxiv_id):
        raise HTTPException(status_code=422, detail=f"not an arXiv id: {raw!r} (expected e.g. 2105.03011)")
    try:
        resp = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", timeout=60)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"could not reach arXiv: {type(exc).__name__}") from exc
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail=f"arXiv has no paper {arxiv_id}")
    if resp.status_code != 200:
        raise HTTPException(status_code=502, detail=f"arXiv answered HTTP {resp.status_code}")
    return _ingest_pdf(resp.content, f"{arxiv_id}.pdf", "arxiv")


@router.get("/papers/{paper_id}", response_model=PaperOut)
def get_paper(paper_id: str) -> PaperOut:
    return _paper_out(paper_id)


@router.get("/papers/{paper_id}/map", response_model=PaperMap)
def get_paper_map(paper_id: str) -> PaperMap:
    return paper_map(STORE.get(paper_id)["paragraphs"])


@router.get("/papers/{paper_id}/pdf")
def get_paper_pdf(paper_id: str) -> Response:
    pdf = STORE.get(paper_id)["pdf"]
    if pdf is None:
        raise HTTPException(status_code=404, detail="this paper has no PDF")
    return Response(pdf, media_type="application/pdf", headers={"Cache-Control": "private, max-age=3600"})


@router.post("/explain", response_model=LevelResult)
def explain(req: ExplainRequest, stream: bool = Query(False, description="stream progress as Server-Sent Events")):
    """Write one explanation level. With ``stream=true`` the response is ``text/event-stream`` with ``stage``
    events (stage, status, detail), then one ``result`` (the LevelResult) or ``error`` (status, detail) event."""
    if not stream:
        return _run_explain(req, lambda *a: None)
    STORE.get(req.paper_id)  # unknown papers fail fast with 404 before the stream opens
    events: queue.Queue = queue.Queue()

    def work() -> None:
        try:
            result = _run_explain(req, lambda s, st, d="": events.put(_sse("stage", {"stage": s, "status": st,
                                                                                  "detail": d})))
            events.put(_sse("result", result.model_dump()))
        except HTTPException as exc:
            events.put(_sse("error", {"status": exc.status_code, "detail": exc.detail}))
        except Exception as exc:  # noqa: BLE001 - reported to the client instead of a broken stream
            log.exception("explain failed")
            events.put(_sse("error", {"status": 500, "detail": f"{type(exc).__name__}: {exc}"}))
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream_events():
        while (item := events.get()) is not None:
            yield item

    return StreamingResponse(stream_events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/card", response_model=Card)
def make_card(req: CardRequest) -> Card:
    paper = STORE.get(req.paper_id)
    cfg = _config(req)
    return orch.explain(paper["paragraphs"], cfg, components=_components(cfg), title=paper["title"])


@router.post("/ask", response_model=Answer)
def ask(req: AskRequest) -> Answer:
    paper = STORE.get(req.paper_id)
    cfg = _config(req)
    try:
        return orch.ask(req.question, paper["paragraphs"], cfg, components=_components(cfg))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


app.include_router(router)
app.include_router(router, prefix="/api")


_NOT_PAGES = ("/api/", "/assets/", "/docs", "/redoc", "/openapi.json")


def mount_web(dist: Path = WEB_DIST) -> bool:
    """Serve the built web app (``make web-build``) at ``/`` with a single-page-app fallback."""
    index = dist / "index.html"
    if not index.is_file():
        return False
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.middleware("http")
    async def browser_navigation(request: Request, call_next):
        # The API is also mounted at "/", so a page URL such as /review/m1 matches an API route.
        # A browser navigating there asks for HTML: give it the app; API clients ask for JSON.
        path = request.url.path
        if (request.method == "GET" and "text/html" in request.headers.get("accept", "")
                and not path.startswith(_NOT_PAGES)):
            target = (dist / path.lstrip("/")).resolve()
            if not (target.is_file() and dist.resolve() in target.parents):
                return FileResponse(index)
        return await call_next(request)

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        target = (dist / path).resolve()
        if path and target.is_file() and dist.resolve() in target.parents:
            return FileResponse(target)
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(index)

    return True


mount_web()
