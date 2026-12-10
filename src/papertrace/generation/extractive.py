"""Extractive baseline: copy the top-ranked sentence per field, with its paragraph id.

This is a *baseline*, not a hidden fallback: every card it produces is labelled
"extractive baseline" in ``Card.meta`` and in the UI.
"""

from __future__ import annotations

import json

from papertrace.common.text import split_sentences
from papertrace.generation.backends import Generator, GeneratorError
from papertrace.generation.prompts import FIELD_QUERIES, Prompt


class ExtractiveGenerator(Generator):
    name = "extractive"
    label = "extractive baseline (copies top M2 sentence per field)"
    supports_rewrite = False

    def __init__(self, retriever, min_words: int = 5, max_words: int = 60):
        self.retriever = retriever
        self.min_words, self.max_words = min_words, max_words

    def _candidates(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        out = []
        for pid, text in items:
            for s in split_sentences(text):
                if self.min_words <= len(s.split()) <= self.max_words:
                    out.append((pid, s))
        return out

    def _best(self, field: str, items: list[tuple[str, str]], used: set[str]) -> tuple[str, str] | None:
        cands = [c for c in self._candidates(items) if c[1] not in used]
        if not cands:
            return None
        query = FIELD_QUERIES.get(field, field)
        scores = self.retriever.score_texts(query, [s for _, s in cands], field=None)
        best = max(range(len(cands)), key=lambda i: scores[i])
        return cands[best]

    def generate(self, prompt: Prompt | str) -> str:
        if not isinstance(prompt, Prompt) or not prompt.evidence:
            raise GeneratorError("the extractive baseline needs a structured Prompt with retrieved evidence")
        if prompt.task == "qa":
            items = prompt.evidence.get("qa", [])
            cands = self._candidates(items) or items
            if not cands:
                return json.dumps({"answer": "The paper does not say.", "cites": []})
            scores = self.retriever.score_texts(prompt.meta.get("question", ""), [s for _, s in cands])
            pid, sent = cands[max(range(len(cands)), key=lambda i: scores[i])]
            return json.dumps({"answer": sent, "cites": [pid]})
        used: set[str] = set()
        fields = {}
        for field, items in prompt.evidence.items():
            if field == "tldr":
                continue
            best = self._best(field, items, used)
            fields[field] = []
            if best:
                used.add(best[1])
                fields[field].append({"claim": best[1], "cites": [best[0]]})
        tldr_best = self._best("tldr", prompt.evidence.get("tldr", []), set())
        return json.dumps({"tldr": tldr_best[1] if tldr_best else "", "fields": fields})
