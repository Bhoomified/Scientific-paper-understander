"""Prompt construction for card generation, rewriting, TLDR and question answering."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from papertrace.common.schema import CARD_FIELDS, Paragraph

FIELD_QUERIES: dict[str, str] = {
    "tldr": "the main contribution and finding of the paper in one sentence",
    "objective": "what problem the paper addresses and what its objective or research question is",
    "method": "the proposed method, model, architecture or approach",
    "setup": "the datasets, benchmarks, metrics and experimental setup used for evaluation",
    "results": "the main quantitative results and comparisons with baselines",
    "claims": "the key claims and contributions stated by the authors",
    "stated_limitations": "limitations, weaknesses, failure cases and future work stated by the authors",
}
FIELD_DESCRIPTIONS: dict[str, str] = {
    "objective": "the problem and goal of the paper",
    "method": "what the authors propose and how it works",
    "setup": "datasets, metrics, baselines and experimental settings",
    "results": "main findings, with numbers exactly as written in the paper",
    "claims": "the authors' central claims or contributions",
    "stated_limitations": "limitations the authors themselves state (empty list if none are stated)",
}

SYSTEM_PROMPT = (
    "You explain computer-science research papers to students. You only state what the given paragraphs "
    "support, you cite paragraph ids for every claim, and you answer with a single JSON object and nothing else."
)


@dataclass
class Prompt:
    """A prompt plus the structured evidence it was built from (used by the extractive baseline)."""

    text: str
    task: str
    system: str = SYSTEM_PROMPT
    evidence: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def messages(self) -> list[dict]:
        return [{"role": "system", "content": self.system}, {"role": "user", "content": self.text}]

    def __str__(self) -> str:
        return self.text


def format_paragraph(p: Paragraph, max_chars: int = 1500) -> str:
    tags = [t for t in (p.role.capitalize() if p.role else "", p.section) if t]
    head = f"[{p.id}]" + (f" ({'; '.join(tags)})" if tags else "")
    text = p.text if len(p.text) <= max_chars else p.text[:max_chars].rsplit(" ", 1)[0] + " ..."
    return f"{head} {text}"


def build_card_prompt(evidence: Mapping[str, Sequence[Paragraph]], title: str = "",
                      fields: Sequence[str] = CARD_FIELDS, max_paragraphs: int = 24) -> Prompt:
    """One prompt listing the union of retrieved paragraphs, with per-field retrieval hints."""
    ordered: dict[str, Paragraph] = {}
    for f in ("tldr", *fields):
        for p in evidence.get(f, []):
            if len(ordered) >= max_paragraphs:
                break
            ordered.setdefault(p.id, p)
    para_block = "\n\n".join(format_paragraph(p) for p in ordered.values())
    hints = "\n".join(f"- {f}: {FIELD_DESCRIPTIONS[f]} (most relevant: "
                      f"{', '.join(p.id for p in evidence.get(f, []) if p.id in ordered) or 'none'})" for f in fields)
    schema = {"tldr": "one sentence", "fields": {f: [{"claim": "...", "cites": ["P1"]}] for f in fields}}
    text = (
        (f"Paper title: {title}\n\n" if title else "")
        + f"Paragraphs from the paper:\n\n{para_block}\n\n"
        "Write an explanation card for a student. Fields:\n" + hints + "\n\n"
        "Rules: every claim is one short sentence supported by the paragraphs it cites; cite ids exactly as "
        "written (e.g. \"P3\"); copy numbers exactly; use 1-3 claims per field; leave a field as [] if the "
        "paragraphs do not support anything for it.\n"
        f"Return JSON with this shape:\n{json.dumps(schema)}"
    )
    ev = {f: [(p.id, p.text) for p in evidence.get(f, [])] for f in ("tldr", *fields)}
    return Prompt(text=text, task="card", evidence=ev, meta={"paragraph_ids": list(ordered)})


def build_rewrite_prompt(claim: str, field_name: str, cited: Sequence[Paragraph], score: float | None = None) -> Prompt:
    """Ask for a restatement of a rejected claim that only says what the cited evidence supports."""
    block = "\n\n".join(format_paragraph(p) for p in cited) or "(no valid paragraphs were cited)"
    text = (
        f"A verifier rejected this claim for the field '{field_name}'"
        + (f" (support score {score:.2f})" if score is not None else "") + f":\n\"{claim}\"\n\n"
        f"Cited paragraphs:\n\n{block}\n\n"
        "Restate the claim so that it says only what these paragraphs support. Keep it to one sentence, copy "
        "numbers and names exactly, and cite the paragraph ids you rely on.\n"
        'Return JSON: {"claim": "...", "cites": ["P1"]}'
    )
    return Prompt(text=text, task="rewrite", evidence={field_name: [(p.id, p.text) for p in cited]},
                  meta={"original": claim, "field": field_name})


def build_tldr_prompt(paragraphs: Sequence[Paragraph], title: str = "") -> Prompt:
    block = "\n\n".join(format_paragraph(p) for p in paragraphs)
    text = ((f"Paper title: {title}\n\n" if title else "") + f"Paragraphs from the paper:\n\n{block}\n\n"
            'Summarise the paper\'s main contribution in one sentence. Return JSON: {"tldr": "..."}')
    return Prompt(text=text, task="tldr", evidence={"tldr": [(p.id, p.text) for p in paragraphs]})


def build_qa_prompt(question: str, paragraphs: Sequence[Paragraph]) -> Prompt:
    block = "\n\n".join(format_paragraph(p) for p in paragraphs)
    text = (f"Paragraphs from the paper:\n\n{block}\n\nQuestion: {question}\n\n"
            "Answer briefly using only these paragraphs and cite the ids you use. If they do not contain the "
            'answer, say "The paper does not say." with no citations.\nReturn JSON: {"answer": "...", "cites": ["P1"]}')
    return Prompt(text=text, task="qa", evidence={"qa": [(p.id, p.text) for p in paragraphs]},
                  meta={"question": question})
