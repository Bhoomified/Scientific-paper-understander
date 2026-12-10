#!/usr/bin/env python
"""Draft silver explanation cards with a larger LLM and keep only fully verified ones.

For each QASPER *training* paper: parse paragraphs, retrieve evidence per field, ask an
OpenAI-compatible endpoint (e.g. vLLM or Ollama serving qwen3:32b) for a card, then keep the card
only if every claim passes the verifier (trained M4 or MiniCheck). Without a configured endpoint
the script exits cleanly and the SFT data simply contains no silver cards.

    PAPERTRACE_LLM_BASE_URL=http://localhost:11434/v1 PAPERTRACE_LLM_MODEL=qwen3:32b \\
        python scripts/build_silver.py --limit 200 --verifier checkpoints/m4_full
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from papertrace.common.config import resolve_path
from papertrace.common.io import read_json, write_jsonl
from papertrace.common.schema import CARD_FIELDS
from papertrace.generation.backends import ENV_BASE_URL, ENV_MODEL, GeneratorError, OpenAICompatGenerator
from papertrace.generation.decoding import decode_card, generate_with_retry
from papertrace.generation.prompts import FIELD_QUERIES, build_card_prompt
from papertrace.parsing.paragraphs import paragraphs_from_sections
from papertrace.retrieval.baselines import BM25Scorer
from papertrace.retrieval.search import Retriever


def load_verifier(spec: str):
    if spec == "minicheck":
        from papertrace.verification.baselines import MiniCheckVerifier

        return MiniCheckVerifier()
    from papertrace.verification.model import Verifier

    return Verifier.load(resolve_path(spec))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qasper", default="data/raw/qasper/qasper-train-v0.3.json")
    ap.add_argument("--out", default="data/silver/cards.jsonl")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--verifier", default="checkpoints/m4_full", help="checkpoint dir or 'minicheck'")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args(argv)
    if not (os.environ.get(ENV_BASE_URL) and os.environ.get(ENV_MODEL)):
        print(f"{ENV_BASE_URL}/{ENV_MODEL} not set: skipping silver cards (offline run).")
        return 0
    gen = OpenAICompatGenerator()
    if not gen.available():
        print(f"endpoint {gen.base_url} is unreachable: skipping silver cards.")
        return 0
    verifier = load_verifier(args.verifier)
    retriever = Retriever(BM25Scorer())
    papers = read_json(resolve_path(args.qasper))
    kept, rows = 0, []
    for i, (pid, paper) in enumerate(papers.items()):
        if i >= args.limit:
            break
        sections = [("Abstract", [paper.get("abstract", "")])] + \
            [(s.get("section_name") or "", s.get("paragraphs", [])) for s in paper.get("full_text", [])]
        paras = paragraphs_from_sections(sections)
        index = {p.id: p for p in paras}
        evidence = {f: [index[h] for h, _ in retriever.search(FIELD_QUERIES[f], paras, k=args.k)]
                    for f in ("tldr", *CARD_FIELDS)}
        prompt = build_card_prompt(evidence, paper.get("title", ""))
        try:
            card, _, err = generate_with_retry(lambda prompt=prompt: gen.generate(prompt), decode_card)
        except GeneratorError as exc:
            print(f"{pid}: generation failed ({exc})", file=sys.stderr)
            continue
        if card is None:
            continue
        claims = [c for cl in card.fields.values() for c in cl]
        ok = bool(claims) and all(
            c.cites and all(x in index for x in c.cites)
            and verifier.is_supported(verifier.score(c.claim, [index[x].text for x in c.cites]))
            for c in claims)
        if ok:
            kept += 1
            rows.append({"paper_id": pid, "prompt": prompt.text, "target": json.dumps(card.model_dump())})
    write_jsonl(resolve_path(args.out), rows)
    print(f"kept {kept} fully verified cards out of {min(args.limit, len(papers))} papers -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
