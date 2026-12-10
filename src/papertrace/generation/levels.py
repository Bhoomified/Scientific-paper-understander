"""Explanation levels produced by M3: quick summary, deep explanation and visual specs.

Each level has (1) the evidence it retrieves (one M2 query per part, with the role prior's field where one
exists), (2) a prompt that carries the reader profile, (3) a pydantic schema for the raw generator output, and
(4) a decoder that reuses the card's strict-parse -> repair -> regenerate-once logic
(:func:`papertrace.generation.decoding.generate_with_retry`).

The visual level returns structured data only (steps, numbers, concept edges); the frontend draws it. The model
never writes drawing code.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError, field_validator

from papertrace.common.schema import GenClaim, Paragraph
from papertrace.generation.decoding import DecodeError, _normalise_claims, parse_json
from papertrace.generation.profile import ReaderProfile, profile_instructions
from papertrace.generation.prompts import FIELD_QUERIES, Prompt, format_paragraph

LEVEL_LABELS = {"summary": "Quick summary", "deep": "Deep explanation", "visual": "Visual explanation"}


@dataclass(frozen=True)
class Part:
    """One retrieval target of a level: its query and the card field whose role prior it uses (or None)."""

    key: str
    title: str
    query: str
    field: str | None


SUMMARY_PARTS: tuple[Part, ...] = (
    Part("tldr", "TLDR", FIELD_QUERIES["tldr"], "tldr"),
    Part("objective", "Objective", FIELD_QUERIES["objective"], "objective"),
    Part("method", "Method", FIELD_QUERIES["method"], "method"),
    Part("setup", "Setup", FIELD_QUERIES["setup"], "setup"),
    Part("results", "Results", FIELD_QUERIES["results"], "results"),
    Part("claims", "Contribution", FIELD_QUERIES["claims"], "claims"),
)
DEEP_PARTS: tuple[Part, ...] = (
    Part("problem", "The problem", FIELD_QUERIES["objective"], "objective"),
    Part("idea", "The key idea", FIELD_QUERIES["claims"], "claims"),
    Part("method", "How the method works", FIELD_QUERIES["method"], "method"),
    Part("experiments", "How they tested it", FIELD_QUERIES["setup"], "setup"),
    Part("results", "What they found", FIELD_QUERIES["results"], "results"),
    Part("limitations", "Limitations", FIELD_QUERIES["stated_limitations"], "stated_limitations"),
    Part("glossary", "Glossary", "definitions of the key technical terms, models, datasets and concepts the paper "
                                 "introduces or relies on", None),
)
VISUAL_PARTS: tuple[Part, ...] = (
    Part("method", "Method flow", "the steps of the proposed method or pipeline, in order, from input to output",
         "method"),
    Part("results", "Results", "tables and sentences reporting numeric results of the proposed method and "
                               "baselines on datasets and metrics", "results"),
    Part("concepts", "Concepts", "the key concepts, models and datasets and how they use, improve on or compare "
                                 "with each other", "claims"),
)
LEVEL_PARTS: dict[str, tuple[Part, ...]] = {"summary": SUMMARY_PARTS, "deep": DEEP_PARTS, "visual": VISUAL_PARTS}
DEEP_SECTION_KEYS = tuple(p.key for p in DEEP_PARTS if p.key != "glossary")
RELATIONS = ("uses", "improves", "compares_with")
MAX_KEY_POINTS, MAX_KEY_NUMBERS, MAX_CONCEPT_NODES = 5, 4, 12


# ---------------------------------------------------------------- raw generator output schemas
def _normalise_cites(v) -> list[str]:
    return GenClaim(claim="x", cites=v if isinstance(v, list) else [v]).cites


class GenNumber(BaseModel):
    value: str
    meaning: str
    cites: list[str] = Field(default_factory=list)

    @field_validator("value", "meaning", mode="before")
    @classmethod
    def _text(cls, v) -> str:
        v = str(v if v is not None else "").strip()
        if not v:
            raise ValueError("must be non-empty")
        return v

    @field_validator("cites", mode="before")
    @classmethod
    def _cites(cls, v):
        return _normalise_cites(v)


class GenSummary(BaseModel):
    tldr: GenClaim | None = None
    key_points: list[GenClaim] = Field(default_factory=list)
    key_numbers: list[GenNumber] = Field(default_factory=list)
    audience: str = ""


class GenAnalogy(BaseModel):
    text: str
    maps_to: str


class GenSection(BaseModel):
    key: str
    plain_explanation: list[GenClaim] = Field(default_factory=list)
    analogy: GenAnalogy | None = None
    why_it_matters: str = ""


class GenTerm(BaseModel):
    term: str
    definition: GenClaim


class GenDeep(BaseModel):
    sections: list[GenSection] = Field(default_factory=list)
    glossary: list[GenTerm] = Field(default_factory=list)


class GenStep(BaseModel):
    id: str
    label: str
    detail: GenClaim
    next: list[str] = Field(default_factory=list)


class GenResult(BaseModel):
    metric: str
    method: str
    dataset: str = ""
    value: str
    cites: list[str] = Field(default_factory=list)
    is_proposed: bool = False

    @field_validator("cites", mode="before")
    @classmethod
    def _cites(cls, v):
        return _normalise_cites(v)


class GenEdge(BaseModel):
    source: str
    target: str
    relation: str
    cites: list[str] = Field(default_factory=list)

    @field_validator("cites", mode="before")
    @classmethod
    def _cites(cls, v):
        return _normalise_cites(v)


class GenVisual(BaseModel):
    method_steps: list[GenStep] = Field(default_factory=list)
    results: list[GenResult] = Field(default_factory=list)
    concept_nodes: list[str] = Field(default_factory=list)
    concept_edges: list[GenEdge] = Field(default_factory=list)


# ---------------------------------------------------------------- decoders
def _claim(obj) -> dict | None:
    items = _normalise_claims(obj) if obj else []
    return items[0] if items else None


def _text(v) -> str:
    return str(v).strip() if isinstance(v, (str, int, float)) else ""


def _validated(model, data: dict):
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise DecodeError(f"schema validation failed: {exc.errors()[0]['msg']}") from exc


def decode_summary(text: str) -> GenSummary:
    obj = parse_json(text)
    numbers = []
    for n in obj.get("key_numbers") or []:
        if isinstance(n, dict) and _text(n.get("value")) and _text(n.get("meaning")):
            numbers.append({"value": _text(n["value"]), "meaning": _text(n["meaning"]), "cites": n.get("cites", [])})
    out = _validated(GenSummary, {
        "tldr": _claim(obj.get("tldr")),
        "key_points": _normalise_claims(obj.get("key_points") or [])[:MAX_KEY_POINTS],
        "key_numbers": numbers[:MAX_KEY_NUMBERS],
        "audience": _text(obj.get("audience", "")),
    })
    if out.tldr is None and not out.key_points:
        raise DecodeError("summary has neither a TLDR nor key points")
    return out


def decode_deep(text: str) -> GenDeep:
    obj = parse_json(text)
    raw_sections = obj.get("sections") or []
    if isinstance(raw_sections, dict):  # {"problem": {...}, ...}
        raw_sections = [{"key": k, **v} for k, v in raw_sections.items() if isinstance(v, dict)]
    sections = []
    for s in raw_sections:
        if not isinstance(s, dict):
            continue
        key = _text(s.get("key") or s.get("title")).lower().replace(" ", "_")
        if key not in DEEP_SECTION_KEYS:
            continue
        analogy = s.get("analogy")
        analogy = ({"text": _text(analogy.get("text")), "maps_to": _text(analogy.get("maps_to"))}
                   if isinstance(analogy, dict) and _text(analogy.get("text")) and _text(analogy.get("maps_to"))
                   else None)
        sections.append({"key": key, "plain_explanation": _normalise_claims(s.get("plain_explanation") or []),
                         "analogy": analogy, "why_it_matters": _text(s.get("why_it_matters", ""))})
    glossary = []
    for g in obj.get("glossary") or []:
        if isinstance(g, dict) and _text(g.get("term")):
            d = _claim({"claim": g.get("definition"), "cites": g.get("cites", [])}) if _text(g.get("definition")) \
                else None
            if d:
                glossary.append({"term": _text(g["term"]), "definition": d})
    if not sections:
        raise DecodeError("deep explanation has no recognised sections")
    return _validated(GenDeep, {"sections": sections, "glossary": glossary})


def decode_visual(text: str) -> GenVisual:
    obj = parse_json(text)
    steps = []
    for i, s in enumerate(obj.get("method_steps") or []):
        if not isinstance(s, dict) or not _text(s.get("label")):
            continue
        detail = _claim({"claim": s.get("detail") or s.get("label"), "cites": s.get("cites", [])})
        nxt = s.get("next") or []
        steps.append({"id": _text(s.get("id")) or f"s{i + 1}", "label": _text(s["label"]), "detail": detail,
                      "next": [_text(n) for n in (nxt if isinstance(nxt, list) else [nxt]) if _text(n)]})
    results = []
    for r in obj.get("results") or []:
        if isinstance(r, dict) and all(_text(r.get(k)) for k in ("metric", "method", "value")):
            results.append({"metric": _text(r["metric"]), "method": _text(r["method"]),
                            "dataset": _text(r.get("dataset", "")), "value": _text(r["value"]),
                            "cites": r.get("cites", []), "is_proposed": bool(r.get("is_proposed", False))})
    concepts = obj.get("concepts") if isinstance(obj.get("concepts"), dict) else obj
    nodes = []
    for n in concepts.get("nodes", concepts.get("concept_nodes")) or []:
        label = _text(n.get("label") if isinstance(n, dict) else n)
        if label and label not in nodes:
            nodes.append(label)
    edges = []
    for e in concepts.get("edges", concepts.get("concept_edges")) or []:
        if isinstance(e, dict) and _text(e.get("source")) and _text(e.get("target")):
            rel = _text(e.get("relation")).lower().replace(" ", "_")
            if rel in RELATIONS:
                edges.append({"source": _text(e["source"]), "target": _text(e["target"]), "relation": rel,
                              "cites": e.get("cites", [])})
    if not (steps or results or edges):
        raise DecodeError("visual spec has no method steps, results or concept edges")
    return _validated(GenVisual, {"method_steps": steps, "results": results,
                                  "concept_nodes": nodes[:MAX_CONCEPT_NODES], "concept_edges": edges})


DECODERS = {"summary": decode_summary, "deep": decode_deep, "visual": decode_visual}


# ---------------------------------------------------------------- prompts
LEVEL_SYSTEM_PROMPT = (
    "You explain computer-science research papers to a specific reader. Every factual statement must be "
    "supported by the paragraphs you cite (ids such as \"P3\"); copy numbers and names exactly. Analogies and "
    "'why it matters' notes are teaching aids and need no citation. Answer with one JSON object and nothing else."
)

_SCHEMAS = {
    "summary": {
        "tldr": {"claim": "one sentence", "cites": ["P1"]},
        "key_points": [{"claim": "...", "cites": ["P2"]}],
        "key_numbers": [{"value": "68.4", "meaning": "what the number measures", "cites": ["P7"]}],
        "audience": "one sentence: who should read this paper and why",
    },
    "deep": {
        "sections": [{"key": "problem", "plain_explanation": [{"claim": "...", "cites": ["P1"]}],
                      "analogy": {"text": "an everyday comparison", "maps_to": "the paper concept it explains"},
                      "why_it_matters": "one sentence"}],
        "glossary": [{"term": "...", "definition": "...", "cites": ["P3"]}],
    },
    "visual": {
        "method_steps": [{"id": "s1", "label": "short step name", "detail": "one sentence", "cites": ["P4"],
                          "next": ["s2"]}],
        "results": [{"metric": "F1", "method": "name", "dataset": "name", "value": "68.4", "cites": ["P7"],
                     "is_proposed": True}],
        "concepts": {"nodes": ["term A", "term B"],
                     "edges": [{"source": "term A", "target": "term B", "relation": "uses", "cites": ["P5"]}]},
    },
}

_RULES = {
    "summary": (
        f"Write a quick summary: a one-sentence TLDR, exactly {MAX_KEY_POINTS} key points (one short sentence "
        f"each, covering problem, method, setup, results and contribution), up to {MAX_KEY_NUMBERS} key numbers "
        "(the value exactly as written in a cited paragraph, and what it measures) and one sentence on who "
        "should read the paper."
    ),
    "deep": (
        "Explain the paper section by section with these keys, in order: "
        + ", ".join(DEEP_SECTION_KEYS) + ". For each section give 1-3 plain_explanation claims in friendly "
        "language with citations, an optional analogy for the hardest idea (its maps_to must name the concept "
        "of one of that section's claims), and one 'why it matters' sentence. Then a glossary of up to 8 terms "
        "this reader may not know, each defined with a citation. Skip a section's claims if the paragraphs say "
        "nothing about it."
    ),
    "visual": (
        "Extract structured data for diagrams. method_steps: 3-7 steps of the method in order, each with a "
        "one-sentence detail and citations, linked by next. results: numeric results only when the number is "
        "written in a cited paragraph (copy it exactly, without units) - mark the paper's own method with "
        "is_proposed. concepts: up to "
        f"{MAX_CONCEPT_NODES} key terms and edges between them with relation uses, improves or compares_with, "
        "each edge citing a paragraph."
    ),
}


def build_level_prompt(level: str, evidence: Mapping[str, Sequence[Paragraph]], profile: ReaderProfile | None,
                       title: str = "", max_paragraphs: int = 24) -> Prompt:
    """One prompt per level listing the union of per-part evidence, with part hints and the reader profile."""
    if level not in LEVEL_PARTS:
        raise ValueError(f"unknown level {level!r}")
    ordered: dict[str, Paragraph] = {}
    for part in LEVEL_PARTS[level]:
        for p in evidence.get(part.key, []):
            if len(ordered) < max_paragraphs:
                ordered.setdefault(p.id, p)
    block = "\n\n".join(format_paragraph(p) for p in ordered.values())
    hints = "\n".join(f"- {part.title}: most relevant {', '.join(p.id for p in evidence.get(part.key, [])) or 'none'}"
                      for part in LEVEL_PARTS[level])
    text = ((f"Paper title: {title}\n\n" if title else "")
            + f"Reader:\n{profile_instructions(profile)}\n\n"
            + f"Paragraphs from the paper:\n\n{block}\n\nRetrieved evidence per part:\n{hints}\n\n"
            + _RULES[level] + "\n" + f"Return JSON with this shape:\n{json.dumps(_SCHEMAS[level])}")
    ev = {part.key: [(p.id, p.text) for p in evidence.get(part.key, [])] for part in LEVEL_PARTS[level]}
    return Prompt(text=text, task=level, system=LEVEL_SYSTEM_PROMPT, evidence=ev,
                  meta={"paragraph_ids": list(ordered), "level": level})
