"""Explanation levels on top of the card pipeline.

``explain_level(paragraphs, level, profile, config) -> LevelResult`` reuses the orchestrator's components,
retrieval with M1's role prior, and the same verify -> rewrite -> withhold check for every factual item:

* summary: TLDR, key points and key numbers are claims; a key number must also occur verbatim in a cited
  paragraph;
* deep: every ``plain_explanation`` claim and glossary definition is a claim; an analogy is kept only when its
  ``maps_to`` concept matches a verified claim of the same section, and it is shown as a teaching aid;
* visual: method-step details and concept edges are claims; a results-chart value is kept only when the number
  occurs in a cited paragraph (checked in code, :func:`number_in_text`).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence

from papertrace.common.logging import get_logger
from papertrace.common.schema import (
    ROLES,
    Analogy,
    Claim,
    ConceptEdge,
    ConceptNode,
    DeepResult,
    DeepSection,
    GlossaryTerm,
    KeyNumber,
    LevelResult,
    MapBlock,
    MethodStep,
    PaperMap,
    Paragraph,
    ResultPoint,
    SummaryResult,
    TrustCounts,
    VisualResult,
)
from papertrace.generation.backends import GeneratorError
from papertrace.generation.decoding import generate_with_retry
from papertrace.generation.levels import (
    DECODERS,
    DEEP_PARTS,
    LEVEL_PARTS,
    MAX_CONCEPT_NODES,
    build_level_prompt,
)
from papertrace.generation.profile import ReaderProfile
from papertrace.pipeline.orchestrator import (
    Components,
    _check_claim,
    _ms,
    get_components,
    load_pipeline_config,
)

log = get_logger(__name__)
STAGES = ("parse", "roles", "retrieve", "generate", "verify")
Progress = Callable[[str, str, str], None]  # (stage, status, detail)
VERIFIED_STATUSES = ("supported", "rewritten")
_STOP = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by", "is", "are", "its", "their",
         "that", "this", "from", "as", "how", "what", "which"}
_NUM = re.compile(r"^[-+]?\d+(?:[.,]\d+)?$")


class LevelUnavailable(RuntimeError):
    """The active generator cannot write this level (e.g. the extractive baseline and the deep level)."""


def _noop(stage: str, status: str, detail: str = "") -> None:
    return None


# ---------------------------------------------------------------- pure checks (unit-tested)
def number_in_text(value: str, texts: Sequence[str]) -> float | None:
    """Return ``value`` as a float when the same number occurs in one of ``texts``, else None.

    ``value`` may carry a trailing ``%``; ``68.4`` does not match ``168.4``, ``68.41`` or ``6.84``.
    """
    v = value.strip().rstrip("%").strip()
    if not _NUM.match(v):
        return None
    pattern = re.compile(r"(?<![\d.,])" + re.escape(v) + r"(?![\d]|[.,]\d)")
    if any(pattern.search(t) for t in texts):
        return float(v.replace(",", "."))
    return None


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in _STOP}


def resolve_maps_to(concept: str, claims: Sequence[Claim]) -> int | None:
    """Index of the verified claim that names ``concept`` (at least 60% of its content words), else None."""
    words = _tokens(concept)
    if not words:
        return None
    best, best_overlap = None, 0.0
    for i, c in enumerate(claims):
        if c.status not in VERIFIED_STATUSES:
            continue
        overlap = len(words & _tokens(c.text)) / len(words)
        if overlap >= 0.6 and overlap > best_overlap:
            best, best_overlap = i, overlap
    return best


def trust_counts(claims: Sequence[Claim]) -> TrustCounts:
    t = TrustCounts()
    for c in claims:
        if c.status == "supported":
            t.verified += 1
        elif c.status == "rewritten":
            t.rewritten += 1
        elif c.status == "withheld":
            t.withheld += 1
        else:
            t.unverified += 1
    return t


def paper_map(paragraphs: Sequence[Paragraph]) -> PaperMap:
    blocks = [MapBlock(id=p.id, section=p.section, page=p.page, role=p.role, role_probs=p.role_probs,
                       n_words=len(p.text.split())) for p in paragraphs]
    counts = {r: sum(b.role == r for b in blocks) for r in ROLES}
    return PaperMap(blocks=blocks, role_counts=counts)


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "node"


# ---------------------------------------------------------------- the level pipeline
class _Checker:
    """Runs the orchestrator's claim check and collects every outcome for trust counts and the withheld list."""

    def __init__(self, index: dict[str, Paragraph], comps: Components, allow_rewrite: bool):
        self.index, self.comps, self.allow_rewrite = index, comps, allow_rewrite
        self.stats = {"invalid_cites": 0, "rewrites": 0}
        self.checked: list[Claim] = []
        self.withheld: list[Claim] = []

    def __call__(self, part: str, text: str, cites: list[str]) -> Claim:
        claim = _check_claim(part, text, cites, self.index, self.comps, self.allow_rewrite, self.stats)
        claim.field = part
        self.checked.append(claim)
        if claim.status == "withheld":
            self.withheld.append(claim)
        return claim

    def reject(self, part: str, text: str, cites: list[str], reason: str) -> None:
        """A factual item that failed a code check (e.g. a number not found in its cited text)."""
        claim = Claim(text=text, cites=cites, status="withheld", field=part, original_text=reason)
        self.checked.append(claim)
        self.withheld.append(claim)


def _cited_texts(index: dict[str, Paragraph], cites: Sequence[str]) -> list[str]:
    return [index[c].text for c in cites if c in index]


def _build_summary(gen, check: _Checker, evidence: dict) -> SummaryResult:
    tldr = None
    if gen.tldr is not None:
        cites = gen.tldr.cites or [p.id for p in evidence.get("tldr", [])]
        tldr = check("tldr", gen.tldr.claim, cites)
    points = [c for c in (check("key_points", k.claim, k.cites) for k in gen.key_points) if c.status != "withheld"]
    numbers = []
    for n in gen.key_numbers:
        text = n.meaning if n.value in n.meaning else f"{n.meaning}: {n.value}"
        if number_in_text(n.value, _cited_texts(check.index, n.cites)) is None:
            check.reject("key_numbers", text, n.cites, f"{n.value} does not occur in the cited paragraphs")
            continue
        claim = check("key_numbers", text, n.cites)
        if claim.status != "withheld":
            numbers.append(KeyNumber(value=n.value, claim=claim))
    if tldr is not None and tldr.status == "withheld":
        tldr = None
    return SummaryResult(tldr=tldr, key_points=points, key_numbers=numbers, audience=gen.audience)


def _build_deep(gen, check: _Checker, notes: list[str]) -> DeepResult:
    titles = {p.key: p.title for p in DEEP_PARTS}
    by_key = {s.key: s for s in gen.sections}
    sections = []
    for key in (p.key for p in DEEP_PARTS if p.key != "glossary"):
        s = by_key.get(key)
        if s is None:
            continue
        claims = [check(key, c.claim, c.cites) for c in s.plain_explanation]
        shown = [c for c in claims if c.status != "withheld"]
        analogy = None
        if s.analogy is not None:
            idx = resolve_maps_to(s.analogy.maps_to, shown)
            if idx is None:
                notes.append(f"analogy for '{titles[key]}' dropped: '{s.analogy.maps_to}' is not a verified claim")
            else:
                analogy = Analogy(text=s.analogy.text, maps_to=s.analogy.maps_to, maps_to_claim=idx)
        if shown or analogy:
            sections.append(DeepSection(key=key, title=titles[key], plain_explanation=shown, analogy=analogy,
                                        why_it_matters=s.why_it_matters if shown else ""))
    glossary = []
    for g in gen.glossary:
        d = check("glossary", g.definition.claim, g.definition.cites)
        if d.status != "withheld":
            glossary.append(GlossaryTerm(term=g.term, definition=d))
    return DeepResult(sections=sections, glossary=glossary)


def _build_visual(gen, check: _Checker) -> VisualResult:
    steps, dropped = [], {}
    for s in gen.method_steps:
        detail = check("method_flow", s.detail.claim, s.detail.cites)
        if detail.status == "withheld":
            dropped[s.id] = s.next
        else:
            steps.append(MethodStep(id=s.id, label=s.label, detail=detail, next=list(s.next)))
    kept = {s.id for s in steps}

    def follow(targets: list[str], seen: set[str]) -> list[str]:
        out = []
        for t in targets:
            if t in kept:
                out.append(t)
            elif t in dropped and t not in seen:  # skip a withheld step but keep the flow connected
                out.extend(follow(dropped[t], seen | {t}))
        return out

    for s in steps:
        s.next = list(dict.fromkeys(follow(s.next, set())))
    if steps and all(not s.next for s in steps) and len(steps) > 1:  # no links given: chain in order
        for a, b in zip(steps, steps[1:], strict=False):
            a.next = [b.id]
    results = []
    for r in gen.results:
        value = number_in_text(r.value, _cited_texts(check.index, r.cites))
        text = f"{r.method} {r.metric}" + (f" on {r.dataset}" if r.dataset else "") + f" = {r.value}"
        if value is None:
            check.reject("results_chart", text, r.cites, f"{r.value} does not occur in the cited paragraphs")
            continue
        results.append(ResultPoint(metric=r.metric, method=r.method, dataset=r.dataset, value=r.value,
                                   numeric=value, cites=[c for c in r.cites if c in check.index],
                                   is_proposed=r.is_proposed))
    edges = []
    for e in gen.concept_edges:
        claim = check("concepts", f"{e.source} {e.relation.replace('_', ' ')} {e.target}", e.cites)
        if claim.status != "withheld":
            edges.append(ConceptEdge(source=_slug(e.source), target=_slug(e.target), relation=e.relation, claim=claim))
    labels: dict[str, str] = {}
    for e in gen.concept_edges:
        for name in (e.source, e.target):
            if _slug(name) in {x.source for x in edges} | {x.target for x in edges}:
                labels.setdefault(_slug(name), name)
    for name in gen.concept_nodes:
        labels.setdefault(_slug(name), name)
    nodes = [ConceptNode(id=k, label=v) for k, v in list(labels.items())[:MAX_CONCEPT_NODES]]
    node_ids = {n.id for n in nodes}
    edges = [e for e in edges if e.source in node_ids and e.target in node_ids]
    return VisualResult(method_flow=steps, results_chart=results, concept_nodes=nodes, concept_edges=edges)


def explain_level(paragraphs: Sequence[Paragraph], level: str, profile: ReaderProfile | None = None,
                  config: dict | str | None = None, components: Components | None = None, title: str = "",
                  progress: Progress | None = None) -> LevelResult:
    """Write one explanation level for already-parsed paragraphs; every factual item is verified."""
    progress = progress or _noop
    if level not in LEVEL_PARTS:
        raise ValueError(f"unknown level {level!r}")
    cfg = load_pipeline_config(config)
    comps = components or get_components(cfg)
    if level not in getattr(comps.generator, "levels", ()):
        raise LevelUnavailable(f"the {getattr(comps.generator, 'label', comps.generator.name)} cannot write the "
                               f"{level} level; configure an LLM backend (e.g. Ollama with qwen3:4b)")
    paragraphs = list(paragraphs)
    if not paragraphs:
        raise ValueError("the paper has no paragraphs")
    progress("parse", "done", f"{len(paragraphs)} paragraphs")
    progress("roles", "done", "M1 roles" if comps.role_predictor is not None else "roles off")
    timings: dict[str, float] = {}
    t_all = time.perf_counter()
    index = {p.id: p for p in paragraphs}
    k = cfg["retriever"].get("k", 4)

    progress("retrieve", "running", comps.retriever.name)
    t0 = time.perf_counter()
    evidence = {part.key: [index[pid] for pid, _ in comps.retriever.search(part.query, paragraphs, field=part.field,
                                                                           k=k)]
                for part in LEVEL_PARTS[level]}
    timings["retrieve"] = _ms(t0)
    progress("retrieve", "done", f"{sum(len(v) for v in evidence.values())} passages")

    meta = {"components": comps.describe(), "notes": list(comps.notes), "n_paragraphs": len(paragraphs),
            "evidence": {k_: [p.id for p in ps] for k_, ps in evidence.items()}, "latency_ms": timings,
            "profile": profile.model_dump() if profile else None}
    progress("generate", "running", getattr(comps.generator, "label", comps.generator.name))
    t0 = time.perf_counter()
    prompt = build_level_prompt(level, evidence, profile, title)
    try:
        gen, raws, err = generate_with_retry(lambda: comps.generator.generate(prompt), DECODERS[level],
                                             cfg.get("generation_attempts", 2))
    except GeneratorError as exc:
        gen, raws, err = None, [], str(exc)
    timings["generate"] = _ms(t0)
    meta["generation_attempts"] = len(raws)
    if gen is None:
        progress("generate", "error", str(err))
        meta["error"] = f"generation failed: {err}"
        timings["total"] = _ms(t_all)
        return LevelResult(level=level, meta=meta)
    progress("generate", "done", f"{len(raws)} attempt(s)")

    progress("verify", "running", getattr(comps.verifier, "name", "off") if comps.verifier else "off")
    t0 = time.perf_counter()
    check = _Checker(index, comps, cfg.get("rewrite", {}).get("enabled", True))
    notes = meta["notes"]
    result = LevelResult(level=level)
    if level == "summary":
        result.summary = _build_summary(gen, check, evidence)
    elif level == "deep":
        if comps.verifier is None:
            notes.append("analogies need verified claims: they are hidden while the verifier is off")
        result.deep = _build_deep(gen, check, notes)
    else:
        result.visual = _build_visual(gen, check)
    timings["verify"] = _ms(t0)
    timings["total"] = _ms(t_all)
    meta.update(check.stats)
    result.withheld = check.withheld
    result.trust = trust_counts(check.checked)
    result.meta = meta
    progress("verify", "done", f"{result.trust.verified + result.trust.rewritten} verified, "
                               f"{result.trust.withheld} withheld")
    return result
