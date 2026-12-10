"""End-to-end evaluation on the annotated test papers (E0/E1/E2 and the ablations).

Two steps, because the metric needs human judgements:

1. ``cards``: run the pipeline under one named condition on every PDF in a folder; write the cards and an
   annotation sheet (one row per generated claim, ``supported`` left empty for the annotator).
2. ``score``: read the filled sheets and report, per condition, the supported-claim rate (fraction of *displayed*
   claims judged supported by their citations), coverage (displayed claims per paper), Wilcoxon tests between
   conditions over papers, bootstrap 95% CIs, and Cohen's kappa where two annotators labelled the same claims.

Conditions (component choices are the same switches the API and UI expose):

    E0  zero-shot generator, BM25, no role prior, no verifier      (plain cited RAG)
    E1  zero-shot generator, M2 + role prior, M4 verifier          (our retrieval + verification, no fine-tuning)
    E2  fine-tuned generator, M2 + role prior, M4 verifier          (full PaperTrace)
    A1..A6 ablations of E2: no verifier, no rewrite, no role prior, BM25, lexical verifier, extractive generator

Example::

    python experiments/e2e_eval.py cards --pdf-dir data/annotated/pdfs --condition E2 --config configs/pipeline.yaml
    python experiments/e2e_eval.py score --sheets "results/e2e_eval/*/annotations_*.csv" --compare E2:E1 E1:E0 E2:A1
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments._util import results_dir  # noqa: E402
from papertrace.common.config import deep_merge, parse_override  # noqa: E402
from papertrace.common.io import read_csv, write_csv, write_json  # noqa: E402
from papertrace.common.logging import get_logger  # noqa: E402
from papertrace.common.stats import bootstrap_ci, cohens_kappa, wilcoxon_signed_rank  # noqa: E402
from papertrace.pipeline.orchestrator import apply_choices, explain, get_components, load_pipeline_config  # noqa: E402

log = get_logger("e2e_eval")

CONDITIONS: dict[str, dict] = {
    "E0": {"choices": {"generator": "zero_shot", "retriever": "bm25", "role_prior": False, "verifier": "off"}},
    "E1": {"choices": {"generator": "zero_shot", "retriever": "m2", "role_prior": True, "verifier": "m4"}},
    "E2": {"choices": {"generator": "fine_tuned", "retriever": "m2", "role_prior": True, "verifier": "m4"}},
    "A1": {"choices": {"generator": "fine_tuned", "retriever": "m2", "role_prior": True, "verifier": "off"}},
    "A2": {"choices": {"generator": "fine_tuned", "retriever": "m2", "role_prior": True, "verifier": "m4"},
           "overrides": {"rewrite": {"enabled": False}}},
    "A3": {"choices": {"generator": "fine_tuned", "retriever": "m2", "role_prior": False, "verifier": "m4"}},
    "A4": {"choices": {"generator": "fine_tuned", "retriever": "bm25", "role_prior": False, "verifier": "m4"}},
    "A5": {"choices": {"generator": "fine_tuned", "retriever": "m2", "role_prior": True, "verifier": "lexical"}},
    "A6": {"choices": {"generator": "extractive", "retriever": "m2", "role_prior": True, "verifier": "m4"}},
}

SHEET_COLUMNS = ["paper", "condition", "field", "claim_index", "claim", "cites", "status", "displayed",
                 "verifier_score", "supported", "annotator"]


def condition_config(name: str, config: str | None, extra: Sequence[str] = ()) -> dict:
    if name not in CONDITIONS:
        raise ValueError(f"unknown condition {name!r}; choose from {sorted(CONDITIONS)}")
    spec = CONDITIONS[name]
    cfg = apply_choices(load_pipeline_config(config), **spec["choices"])
    cfg = deep_merge(cfg, spec.get("overrides", {}))
    for o in extra:
        cfg = deep_merge(cfg, parse_override(o))
    return cfg


def card_rows(paper: str, condition: str, card) -> list[dict]:
    """One annotation row per claim; withheld claims are listed (not displayed) so coverage can be audited."""
    rows = []
    claims = [(f, c, True) for f, cs in card.fields.items() for c in cs] + [(c.field or "", c, False)
                                                                           for c in card.withheld]
    if card.tldr:
        rows.append({"paper": paper, "condition": condition, "field": "tldr", "claim_index": 0, "claim": card.tldr,
                     "cites": "", "status": "tldr", "displayed": True, "verifier_score": card.tldr_score,
                     "supported": "", "annotator": ""})
    for i, (f, c, shown) in enumerate(claims, 1):
        rows.append({"paper": paper, "condition": condition, "field": f, "claim_index": i, "claim": c.text,
                     "cites": " ".join(c.cites), "status": c.status, "displayed": shown,
                     "verifier_score": "" if c.score is None else round(c.score, 4), "supported": "",
                     "annotator": ""})
    return rows


def run_cards(pdf_dir: Path, condition: str, config: str | None, extra: Sequence[str], out_root: Path) -> Path:
    cfg = condition_config(condition, config, extra)
    comps = get_components(cfg)
    out = out_root / condition
    (out / "cards").mkdir(parents=True, exist_ok=True)
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"no PDFs in {pdf_dir}")
    rows: list[dict] = []
    for pdf in pdfs:
        card = explain(pdf, cfg, components=comps, title=pdf.stem)
        write_json(out / "cards" / f"{pdf.stem}.json", json.loads(card.model_dump_json()))
        rows.extend(card_rows(pdf.stem, condition, card))
        log.info("%s %s: %d claims", condition, pdf.stem, sum(len(v) for v in card.fields.values()))
    sheet = out / f"annotations_{condition}.csv"
    write_csv(sheet, rows, fieldnames=SHEET_COLUMNS)
    return sheet


def _truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y", "supported"}


def per_paper_rates(rows: Sequence[dict]) -> dict[str, dict[str, float]]:
    """condition -> paper -> supported-claim rate among displayed, annotated claims (first annotator per claim)."""
    seen: set[tuple] = set()
    acc: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not _truthy(r.get("displayed")) or str(r.get("supported", "")).strip() == "":
            continue
        key = (r["condition"], r["paper"], r["field"], str(r["claim_index"]))
        if key in seen:
            continue
        seen.add(key)
        acc[r["condition"]][r["paper"]].append(_truthy(r["supported"]))
    return {c: {p: sum(v) / len(v) for p, v in papers.items()} for c, papers in acc.items()}


def coverage(rows: Sequence[dict]) -> dict[str, float]:
    per: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for r in rows:
        if _truthy(r.get("displayed")) and r.get("field") != "tldr":
            per[r["condition"]][r["paper"]].add((r["field"], str(r["claim_index"])))
    return {c: sum(len(s) for s in papers.values()) / len(papers) for c, papers in per.items()}


def agreement(rows: Sequence[dict]) -> float | None:
    """Cohen's kappa over claims labelled by exactly two different annotators."""
    labels: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for r in rows:
        if str(r.get("supported", "")).strip() and r.get("annotator"):
            labels[(r["condition"], r["paper"], r["field"], str(r["claim_index"]))][r["annotator"]] = _truthy(
                r["supported"])
    pairs = [list(v.values()) for v in labels.values() if len(v) == 2]
    if len(pairs) < 2:
        return None
    return cohens_kappa([a for a, _ in pairs], [b for _, b in pairs])


def score(sheets: Sequence[str], compare: Sequence[str], out_root: Path, seed: int = 0) -> dict:
    rows = [r for s in sheets for r in read_csv(s)]
    if not rows:
        raise FileNotFoundError("no annotation rows found")
    rates = per_paper_rates(rows)
    cov = coverage(rows)
    summary = []
    for cond, papers in sorted(rates.items()):
        vals = list(papers.values())
        point, lo, hi = bootstrap_ci(vals, seed=seed)
        summary.append({"condition": cond, "papers": len(vals), "supported_claim_rate": point,
                        "ci_low": lo, "ci_high": hi, "claims_per_paper": cov.get(cond, 0.0)})
    tests = []
    for pair in compare:
        a, b = pair.split(":")
        common = sorted(set(rates.get(a, {})) & set(rates.get(b, {})))
        if len(common) < 2:
            log.warning("comparison %s needs papers annotated under both conditions", pair)
            continue
        res = wilcoxon_signed_rank([rates[a][p] for p in common], [rates[b][p] for p in common])
        tests.append({"a": a, "b": b, "papers": len(common), **res})
    write_csv(out_root / "e2e_eval_summary.csv", summary)
    if tests:
        write_csv(out_root / "e2e_eval_wilcoxon.csv", tests)
    kappa = agreement(rows)
    write_json(out_root / "e2e_eval_agreement.json", {"cohens_kappa": kappa})
    return {"summary": summary, "tests": tests, "kappa": kappa}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cards", help="run one condition on a folder of PDFs and write an annotation sheet")
    c.add_argument("--pdf-dir", required=True, type=Path)
    c.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    c.add_argument("--config", default=None)
    c.add_argument("--set", nargs="*", default=[], help="extra config overrides, key.path=value")
    c.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("score", help="score filled annotation sheets")
    s.add_argument("--sheets", required=True, help="glob of annotation CSVs")
    s.add_argument("--compare", nargs="*", default=["E2:E1", "E1:E0", "E2:A1"])
    s.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    out_root = args.out or results_dir("e2e_eval")
    if args.cmd == "cards":
        print(run_cards(args.pdf_dir, args.condition, args.config, args.set, out_root))
    else:
        res = score(sorted(glob.glob(args.sheets)), args.compare, out_root)
        print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
