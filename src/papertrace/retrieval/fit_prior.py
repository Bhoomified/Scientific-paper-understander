"""Fit the role prior from M1 predictions on gold evidence and tune lambda on dev.

* field ``tldr``: SciTLDR training queries, evidence = oracle sentence (role from M1 in abstract context);
* card fields: QASPER training questions mapped to fields by keyword rules, evidence = gold paragraphs.

lambda is chosen on dev and stored in the JSON so the pipeline uses the tuned value: on the SciTLDR dev proxy when
the retriever was trained on SciTLDR (tiny mode), on QASPER dev questions mapped to card fields when it was trained on
QASPER (full mode). The ``tldr`` row always comes from SciTLDR training data (``role_prior.scitldr_train``).

    python -m papertrace.retrieval.fit_prior --m1 checkpoints/m1_tiny --m2 checkpoints/m2_tiny
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_json
from papertrace.common.logging import get_logger
from papertrace.common.schema import Paragraph
from papertrace.retrieval.dataset import RetrievalExample, load_qasper, load_scitldr_proxy
from papertrace.retrieval.role_prior import RolePrior
from papertrace.retrieval.search import DenseScorer, Retriever
from papertrace.retrieval.train import evaluate_scorer

log = get_logger(__name__)


def candidate_roles(predictor, examples: Sequence[RetrievalExample], sentence_level: bool) -> list[list[dict]]:
    """Role distribution of every candidate.

    For sentence candidates (SciTLDR) the whole candidate list is one M1 document, so each sentence is
    classified in context; for paragraph candidates (QASPER) the paragraph's sentences are averaged.
    """
    if sentence_level:
        probs = predictor.predict_sentences([ex.candidates for ex in examples])
        return [[dict(zip(predictor.labels, map(float, row), strict=True)) for row in pr] for pr in probs]
    out = []
    for ex in examples:
        paras = [Paragraph(id=c, text=t) for c, t in zip(ex.cand_ids, ex.candidates, strict=True)]
        out.append([p.role_probs for p in predictor.predict(paras)])
    return out


def positive_pairs(examples, roles) -> list[tuple[str | None, dict]]:
    pairs = []
    for ex, rp in zip(examples, roles, strict=True):
        for cid in ex.positives:
            pairs.append((ex.field, rp[ex.cand_ids.index(cid)]))
    return pairs


def tune_lambda(scorer, prior: RolePrior, examples, roles, lambdas: Sequence[float], tau: float = 0.05) -> list[dict]:
    """Dev MRR for each lambda (lambda = 0 is the plain retriever)."""
    rows = []
    by_id = {ex.qid: r for ex, r in zip(examples, roles, strict=True)}
    for lam in lambdas:
        retr = Retriever(scorer, prior, lam, tau)
        rep = evaluate_scorer(lambda ex, retr=retr: retr.score_texts(ex.query, ex.candidates, ex.field, by_id[ex.qid]),
                              examples)
        rows.append({"lambda": lam, **{k: v for k, v in rep.items() if k != "rankings"}})
    return rows


def fit(m1_dir: str | Path, m2_dir: str | Path, cfg: dict, qasper_train: str | None = None, subset: int | None = None,
        qasper_limit: int = 300) -> dict:
    from papertrace.roles.predict import RolePredictor

    predictor = RolePredictor.load(resolve_path(m1_dir))
    d = cfg["data"]
    on_qasper = d.get("source") == "qasper"
    rp = cfg.get("role_prior", {})
    scitldr_train = rp.get("scitldr_train", "data/raw/scitldr/AIC/train.jsonl") if on_qasper else d["train"]
    train_ex = load_scitldr_proxy(resolve_path(scitldr_train), subset)
    pairs = positive_pairs(train_ex, candidate_roles(predictor, train_ex, True))
    if on_qasper:
        qasper_train = qasper_train or d["train"]
        dev_ex = [ex for ex in load_qasper(resolve_path(d["dev"]), subset) if ex.field]
        dev_roles = candidate_roles(predictor, dev_ex, False)
    else:
        dev_ex = load_scitldr_proxy(resolve_path(d["dev"]), subset)
        dev_roles = candidate_roles(predictor, dev_ex, True)
    qpath = resolve_path(qasper_train) if qasper_train else None
    if qpath is not None and qpath.exists():
        q_ex = [ex for ex in load_qasper(qpath, limit=qasper_limit) if ex.field]
        pairs += positive_pairs(q_ex, candidate_roles(predictor, q_ex, False))
        log.info("role prior: %d QASPER questions mapped to card fields", len(q_ex))
    prior = RolePrior.fit(pairs, alpha=cfg.get("role_prior", {}).get("alpha", 1.0))
    scorer = DenseScorer.load(resolve_path(m2_dir))
    lambdas = cfg.get("role_prior", {}).get("lambdas", [0.0, 0.5, 1.0])
    rows = tune_lambda(scorer, prior, dev_ex, dev_roles, lambdas, cfg["train"].get("tau", 0.05))
    best = max(rows, key=lambda r: (r["mrr"], -r["lambda"]))
    prior.lam = float(best["lambda"])
    return {"prior": prior, "dev_rows": rows, "best_lambda": prior.lam}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/m2_tiny.yaml")
    ap.add_argument("--m1", default="checkpoints/m1_tiny")
    ap.add_argument("--m2", default="checkpoints/m2_tiny")
    ap.add_argument("--qasper-train", default="data/raw/qasper/qasper-train-v0.3.json")
    ap.add_argument("--subset", type=int, default=None)
    args = ap.parse_args(argv)
    res = fit(args.m1, args.m2, load_config(args.config), args.qasper_train, args.subset,
              qasper_limit=args.subset or 300)
    out = resolve_path(args.m2)
    res["prior"].save(out / "role_prior.json")
    write_json(out / "role_prior_dev.json", res["dev_rows"])
    log.info("lambda=%s (dev MRR by lambda: %s)", res["best_lambda"],
             {r["lambda"]: round(r["mrr"], 4) for r in res["dev_rows"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
