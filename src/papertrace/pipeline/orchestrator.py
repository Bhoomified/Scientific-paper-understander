"""PaperTrace pipeline.

``explain(pdf_path_or_paragraphs, config) -> Card``: every component is chosen by config and can be
swapped for its baseline (the demo's sidebar toggles map onto :func:`apply_choices`).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from papertrace.common.config import deep_merge, load_config, resolve_path
from papertrace.common.io import read_json
from papertrace.common.logging import get_logger
from papertrace.common.schema import CARD_FIELDS, Answer, Card, Claim, Paragraph
from papertrace.generation.backends import Generator, GeneratorError, create_generator
from papertrace.generation.decoding import (
    DecodeError,
    decode_answer,
    decode_card,
    decode_claim,
    generate_with_retry,
)
from papertrace.generation.prompts import (
    FIELD_QUERIES,
    build_card_prompt,
    build_qa_prompt,
    build_rewrite_prompt,
)
from papertrace.parsing.pdf_parser import parse_document
from papertrace.retrieval.search import Retriever, load_retriever

log = get_logger(__name__)
DEFAULT_CONFIG = "configs/pipeline.yaml"
ENV_OLLAMA_URL = "PAPERTRACE_OLLAMA_URL"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class ComponentError(RuntimeError):
    """A configured component cannot be loaded (e.g. its checkpoint has not been trained yet)."""


@dataclass
class Components:
    retriever: Retriever
    generator: Generator
    role_predictor: object | None = None
    verifier: object | None = None
    notes: list[str] = field(default_factory=list)

    def describe(self) -> dict:
        return {"roles": "M1" if self.role_predictor is not None else "off", "retriever": self.retriever.name,
                "generator": getattr(self.generator, "label", self.generator.name),
                "generator_backend": self.generator.name,
                "verifier": getattr(self.verifier, "name", "off") if self.verifier is not None else "off"}


def load_pipeline_config(config: dict | str | Path | None = None, overrides: dict | None = None) -> dict:
    if config is None or isinstance(config, (str, Path)):
        cfg = load_config(config or DEFAULT_CONFIG)
    else:
        cfg = config
    return deep_merge(cfg, overrides or {})


def apply_choices(cfg: dict, generator: str | None = None, retriever: str | None = None,
                  role_prior: bool | None = None, verifier: str | None = None, ollama_model: str | None = None,
                  ollama_url: str | None = None) -> dict:
    """Map UI/API choices onto config: generator fine_tuned|zero_shot|extractive|auto|ollama, retriever
    m2|bm25|tfidf, verifier m4|lexical|off. ``ollama`` points the zero-shot variant at a local Ollama model."""
    out = json.loads(json.dumps(cfg))
    if generator == "ollama":
        if not ollama_model:
            raise ValueError("choose an Ollama model (e.g. qwen3:4b)")
        url = (ollama_url or os.environ.get(ENV_OLLAMA_URL, DEFAULT_OLLAMA_URL)).rstrip("/")
        variant = out["generator"]["variants"].setdefault("zero_shot", {"backend": "openai_compat"})
        variant["backend"] = "openai_compat"
        variant["openai_compat"] = {**variant.get("openai_compat", {}), "base_url": f"{url}/v1",
                                    "model": ollama_model, "label": f"{ollama_model} via Ollama (zero-shot)"}
        generator = "zero_shot"
    if generator:
        if generator not in out["generator"]["variants"]:
            raise ValueError(f"unknown generator choice {generator!r}")
        out["generator"]["active"] = generator
    if retriever:
        backend = {"m2": "dense", "bm25": "bm25", "tfidf": "tfidf"}.get(retriever)
        if backend is None:
            raise ValueError(f"unknown retriever choice {retriever!r}")
        out["retriever"]["backend"] = backend
    if role_prior is not None:
        out["retriever"]["role_prior"] = bool(role_prior)
    if verifier:
        if verifier not in ("m4", "lexical", "off"):
            raise ValueError(f"unknown verifier choice {verifier!r}")
        out["verifier"]["backend"] = verifier
    return out


def _load_verifier(vcfg: dict):
    backend = vcfg.get("backend", "m4")
    if backend == "off":
        return None
    if backend == "lexical":
        from papertrace.verification.baselines import LexicalOverlapVerifier

        path = resolve_path(vcfg.get("lexical_threshold_path", ""))
        thr = read_json(path)["threshold"] if path.is_file() else 0.5
        return LexicalOverlapVerifier(thr)
    if backend == "m4":
        from papertrace.verification.model import Verifier

        path = resolve_path(vcfg["checkpoint"])
        if not (path / "model.pt").exists():
            raise ComponentError(f"M4 checkpoint missing at {path}: run `make train-tiny` or choose another verifier")
        return Verifier.load(path)
    raise ComponentError(f"unknown verifier backend {backend!r}")


def build_components(cfg: dict) -> Components:
    notes = []
    role_predictor = None
    rcfg = cfg.get("roles", {})
    if rcfg.get("enabled", True):
        from papertrace.roles.predict import RolePredictor

        path = resolve_path(rcfg["checkpoint"])
        if not (path / "model.pt").exists():
            raise ComponentError(f"M1 checkpoint missing at {path}: run `make train-tiny` or set roles.enabled=false")
        role_predictor = RolePredictor.load(path)
    rtr = cfg["retriever"]
    if rtr.get("backend") == "dense" and not (resolve_path(rtr["checkpoint"]) / "model.pt").exists():
        raise ComponentError(f"M2 checkpoint missing at {resolve_path(rtr['checkpoint'])}: run `make train-tiny` "
                             "or choose the BM25 retriever")
    if rtr.get("role_prior") and role_predictor is None:
        notes.append("role prior disabled because M1 roles are off")
        rtr = {**rtr, "role_prior": False}
    try:
        retriever = load_retriever(rtr)
    except FileNotFoundError as exc:
        raise ComponentError(str(exc)) from exc
    gcfg = cfg["generator"]
    variant = gcfg["variants"][gcfg.get("active", "auto")]
    try:
        generator = create_generator(variant, retriever=retriever)
    except (GeneratorError, OSError, ImportError) as exc:
        raise ComponentError(f"generator '{gcfg.get('active')}' unavailable: {exc}") from exc
    if generator.name == "extractive":
        notes.append("no generative backend configured: showing the extractive baseline")
    return Components(retriever, generator, role_predictor, _load_verifier(cfg.get("verifier", {})), notes)


_CACHE: dict[str, Components] = {}


def get_components(cfg: dict) -> Components:
    key = json.dumps(cfg, sort_keys=True, default=str)
    if key not in _CACHE:
        _CACHE[key] = build_components(cfg)
    return _CACHE[key]


def _ms(t0: float) -> float:
    return round(1000 * (time.perf_counter() - t0), 2)


def prepare_paragraphs(source, cfg: dict, comps: Components, timings: dict) -> list[Paragraph]:
    t0 = time.perf_counter()
    if isinstance(source, (str, Path, bytes, bytearray)):
        pcfg = cfg.get("parser", {})
        paragraphs = parse_document(source, pcfg.get("grobid_url"), min_chars=pcfg.get("min_chars", 40),
                                    max_words=pcfg.get("max_words", 220))
    else:
        paragraphs = list(source)
    timings["parse"] = _ms(t0)
    if not paragraphs:
        raise ValueError("the paper has no paragraphs")
    t0 = time.perf_counter()
    if comps.role_predictor is not None and any(p.role_probs is None for p in paragraphs):
        paragraphs = comps.role_predictor.predict(paragraphs)
    timings["roles"] = _ms(t0)
    return paragraphs


def _verify(verifier, text: str, cited: Sequence[Paragraph]) -> tuple[float | None, bool | None]:
    if verifier is None:
        return None, None
    score = verifier.score(text, [p.text for p in cited]) if cited else 0.0
    return float(score), bool(cited) and verifier.is_supported(score)


def _check_claim(field_name: str, text: str, cites: list[str], index: dict[str, Paragraph], comps: Components,
                 allow_rewrite: bool, stats: dict) -> Claim:
    valid = [c for c in dict.fromkeys(cites) if c in index]
    stats["invalid_cites"] += len(set(cites) - set(valid))
    cited = [index[c] for c in valid]
    score, ok = _verify(comps.verifier, text, cited)
    if comps.verifier is None:
        return Claim(text=text, cites=valid, verified=False, score=None, status="unverified")
    if ok:
        return Claim(text=text, cites=valid, verified=True, score=score, status="supported")
    if allow_rewrite and comps.generator.supports_rewrite:
        stats["rewrites"] += 1
        prompt = build_rewrite_prompt(text, field_name, cited, score)
        try:
            new = decode_claim(comps.generator.generate(prompt))
            new_valid = [c for c in dict.fromkeys(new.cites) if c in index] or valid
            new_score, new_ok = _verify(comps.verifier, new.claim, [index[c] for c in new_valid])
            if new_ok:
                return Claim(text=new.claim, cites=new_valid, verified=True, score=new_score, status="rewritten",
                             original_text=text)
            return Claim(text=new.claim, cites=new_valid, verified=False, score=new_score, status="withheld",
                         original_text=text)
        except (DecodeError, GeneratorError) as exc:
            log.warning("rewrite failed: %s", exc)
    return Claim(text=text, cites=valid, verified=False, score=score, status="withheld")


def explain(source: str | Path | bytes | Sequence[Paragraph], config: dict | str | Path | None = None,
            components: Components | None = None, title: str = "") -> Card:
    """Produce a verified explanation card for a PDF (path/bytes) or a list of paragraphs."""
    cfg = load_pipeline_config(config)
    comps = components or get_components(cfg)
    timings: dict[str, float] = {}
    t_all = time.perf_counter()
    paragraphs = prepare_paragraphs(source, cfg, comps, timings)
    index = {p.id: p for p in paragraphs}
    fields = cfg.get("fields", list(CARD_FIELDS))
    k = cfg["retriever"].get("k", 4)
    t0 = time.perf_counter()
    evidence = {f: [index[pid] for pid, _ in comps.retriever.search(FIELD_QUERIES[f], paragraphs, field=f, k=k)]
                for f in ("tldr", *fields)}
    timings["retrieve"] = _ms(t0)
    meta = {"components": comps.describe(), "notes": list(comps.notes), "n_paragraphs": len(paragraphs),
            "evidence": {f: [p.id for p in ps] for f, ps in evidence.items()}, "latency_ms": timings}
    t0 = time.perf_counter()
    prompt = build_card_prompt(evidence, title, fields)
    try:
        gen, raws, err = generate_with_retry(lambda: comps.generator.generate(prompt), decode_card,
                                             cfg.get("generation_attempts", 2))
    except GeneratorError as exc:
        gen, raws, err = None, [], str(exc)
    timings["generate"] = _ms(t0)
    meta["generation_attempts"] = len(raws)
    if gen is None:
        timings["total"] = _ms(t_all)
        meta["error"] = f"generation failed: {err}"
        return Card(tldr="", fields={f: [] for f in fields}, meta=meta)
    t0 = time.perf_counter()
    stats = {"invalid_cites": 0, "rewrites": 0}
    out_fields: dict[str, list[Claim]] = {f: [] for f in fields}
    withheld: list[Claim] = []
    allow_rewrite = cfg.get("rewrite", {}).get("enabled", True)
    for f in fields:
        for gc in gen.fields.get(f, []):
            claim = _check_claim(f, gc.claim, gc.cites, index, comps, allow_rewrite, stats)
            claim.field = f
            (withheld if claim.status == "withheld" else out_fields[f]).append(claim)
    cited_ids = {c for cl in out_fields.values() for x in cl for c in x.cites}
    tldr_ev = [index[i] for i in dict.fromkeys([*(p.id for p in evidence["tldr"]), *sorted(cited_ids)])]
    tldr_score, tldr_ok = _verify(comps.verifier, gen.tldr, tldr_ev) if gen.tldr else (None, None)
    timings["verify"] = _ms(t0)
    timings["total"] = _ms(t_all)
    meta.update(stats)
    return Card(tldr=gen.tldr, tldr_verified=tldr_ok, tldr_score=tldr_score, fields=out_fields, withheld=withheld,
                meta=meta)


def ask(question: str, paragraphs: Sequence[Paragraph], config: dict | str | Path | None = None,
        components: Components | None = None) -> Answer:
    """Answer a question with cited paragraphs, verified like a card claim (no rewrite)."""
    if not question.strip():
        raise ValueError("question must be non-empty")
    cfg = load_pipeline_config(config)
    comps = components or get_components(cfg)
    index = {p.id: p for p in paragraphs}
    hits = comps.retriever.search(question, list(paragraphs), k=cfg["retriever"].get("k", 4))
    prompt = build_qa_prompt(question, [index[h] for h, _ in hits])
    try:
        out, _, err = generate_with_retry(lambda: comps.generator.generate(prompt), decode_answer)
    except GeneratorError as exc:
        out, err = None, str(exc)
    if out is None:
        return Answer(question=question, answer=f"(generation failed: {err})", status="error")
    cites = [c for c in out["cites"] if c in index]
    score, ok = _verify(comps.verifier, out["answer"], [index[c] for c in cites])
    status = "unverified" if comps.verifier is None else ("supported" if ok else "withheld")
    return Answer(question=question, answer=out["answer"], cites=cites, verified=ok, score=score, status=status)
