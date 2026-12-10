"""H2 on QASPER: does the role prior raise evidence Recall@10 of a trained retriever?

Evaluates, on the QASPER *test* split, BM25 and the given dense checkpoint with lambda = 0 (plain retriever) and with
the role prior fitted by ``papertrace.retrieval.fit_prior`` (lambda tuned on dev and stored in ``role_prior.json``).
Reports Recall@1/3/5/10 and MRR, and a paired bootstrap 95% CI of the per-question Recall@10 difference (the same per-question recall that the
table averages).

Example (GPU, after the notebook has trained M1 and M2 full)::

    python experiments/m2_qasper_eval.py --m2 checkpoints/m2_full --m1 checkpoints/m1_full_seed0 --name full
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments._util import results_dir  # noqa: E402
from papertrace.common.config import resolve_path  # noqa: E402
from papertrace.common.io import write_csv  # noqa: E402
from papertrace.common.metrics import recall_at_k  # noqa: E402
from papertrace.common.stats import paired_bootstrap_diff  # noqa: E402
from papertrace.retrieval.baselines import BM25Scorer  # noqa: E402
from papertrace.retrieval.dataset import load_qasper  # noqa: E402
from papertrace.retrieval.fit_prior import candidate_roles  # noqa: E402
from papertrace.retrieval.role_prior import RolePrior  # noqa: E402
from papertrace.retrieval.search import DenseScorer, Retriever  # noqa: E402
from papertrace.retrieval.train import evaluate_scorer  # noqa: E402

KS = (1, 3, 5, 10)


def evaluate(examples, retrievers: dict[str, Retriever], roles) -> tuple[list[dict], dict[str, list[float]]]:
    by_id = {ex.qid: r for ex, r in zip(examples, roles, strict=True)}
    rows, hits10 = [], {}
    for name, retr in retrievers.items():
        rep = evaluate_scorer(lambda ex, retr=retr: retr.score_texts(ex.query, ex.candidates, ex.field, by_id[ex.qid]),
                              examples, KS)
        rows.append({"model": name, "n_questions": len(examples),
                     **{k: v for k, v in rep.items() if k != "rankings"}})
        hits10[name] = [recall_at_k(r, ex.positives, 10) for r, ex in zip(rep["rankings"], examples, strict=True)]
    return rows, hits10


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m2", required=True, help="dense retriever checkpoint with role_prior.json")
    ap.add_argument("--m1", required=True, help="role classifier checkpoint")
    ap.add_argument("--qasper-test", default="data/raw/qasper/qasper-test-v0.3.json")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--name", default="full")
    args = ap.parse_args(argv)
    from papertrace.roles.predict import RolePredictor

    examples = [ex for ex in load_qasper(resolve_path(args.qasper_test), args.subset) if ex.positives]
    roles = candidate_roles(RolePredictor.load(resolve_path(args.m1)), examples, False)
    dense = DenseScorer.load(resolve_path(args.m2))
    prior = RolePrior.load(resolve_path(args.m2) / "role_prior.json")
    retrievers = {"bm25": Retriever(BM25Scorer()), "dense": Retriever(dense, tau=args.tau),
                  "dense+role_prior": Retriever(dense, prior, prior.lam, args.tau)}
    rows, hits10 = evaluate(examples, retrievers, roles)
    out = results_dir()
    write_csv(out / f"m2_qasper_{args.name}.csv", rows)
    write_csv(out / f"m2_qasper_{args.name}_bootstrap.csv",
              [{"comparison": "Recall@10(dense+role_prior) - Recall@10(dense)", "lambda": prior.lam,
                **paired_bootstrap_diff(hits10["dense"], hits10["dense+role_prior"])}])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
