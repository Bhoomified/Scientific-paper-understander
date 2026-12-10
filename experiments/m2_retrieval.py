"""Table 2 - M2 proxy on SciTLDR-AIC: BM25, TF-IDF, untuned encoder, tiny bi-encoder, + role prior (M1)."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence

import numpy as np

from experiments._util import CHECKPOINTS, results_dir, summarize_runs, write_curve
from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_csv, write_json, write_jsonl
from papertrace.common.metrics import reciprocal_rank
from papertrace.common.seed import set_seed
from papertrace.common.stats import paired_bootstrap_diff
from papertrace.common.vocab import build_tokenizer
from papertrace.retrieval.baselines import BM25Scorer, TfidfScorer
from papertrace.retrieval.dataset import load_scitldr_proxy
from papertrace.retrieval.fit_prior import candidate_roles, fit
from papertrace.retrieval.model import build_model
from papertrace.retrieval.search import DenseScorer, Retriever
from papertrace.retrieval.train import evaluate_scorer, train

KS = (1, 3, 5, 10)
METRICS = [*(f"recall@{k}" for k in KS), "mrr"]


def _eval(name: str, seed: int, retr: Retriever, examples, roles=None) -> tuple[dict, list[float]]:
    by_id = {ex.qid: r for ex, r in zip(examples, roles, strict=True)} if roles is not None else {}
    rep = evaluate_scorer(lambda ex: retr.score_texts(ex.query, ex.candidates, ex.field, by_id.get(ex.qid)), examples, KS)
    rr = [reciprocal_rank(r, ex.positives) for r, ex in zip(rep["rankings"], examples, strict=True)]
    return {"model": name, "seed": seed, **{m: rep[m] for m in METRICS}, "_rankings": rep["rankings"]}, rr


def run(seeds: Sequence[int], subset: int | None = None, config: str = "configs/m2_tiny.yaml",
        m1_checkpoint: str = "checkpoints/m1_tiny") -> list[dict]:
    from papertrace.roles.predict import RolePredictor

    cfg = load_config(config)
    d = cfg["data"]
    test_ex = load_scitldr_proxy(resolve_path(d["test"]), subset)
    predictor = RolePredictor.load(resolve_path(m1_checkpoint))
    test_roles = candidate_roles(predictor, test_ex, True)
    rows, stats, lambda_rows, sig = [], [], [], []
    for seed in seeds:
        for name, scorer in (("bm25", BM25Scorer()), ("tfidf", TfidfScorer())):
            rows.append(_eval(name, seed, Retriever(scorer), test_ex)[0])
        # Untuned encoder: same architecture and vocabulary, random initialisation, no training.
        set_seed(seed)
        train_ex = load_scitldr_proxy(resolve_path(d["train"]), subset)
        tok = build_tokenizer("tiny", [e.query for e in train_ex] + [c for e in train_ex for c in e.candidates],
                              max_length=cfg["model"]["max_tokens"], min_freq=cfg["model"].get("min_freq", 2))
        untuned = DenseScorer(build_model(cfg, len(tok.vocab)), tok, cfg["model"]["max_tokens"])
        rows.append(_eval("untuned_encoder", seed, Retriever(untuned), test_ex)[0])
        out = CHECKPOINTS / ("m2_tiny" if seed == seeds[0] else f"runs/m2_tiny_seed{seed}")
        res = train(cfg, subset, seed, out)
        write_curve(f"m2_tiny_seed{seed}", res["history"])
        dense = DenseScorer.load(out)
        n_cands = sum(len(e.candidates) for e in test_ex)
        t0 = time.perf_counter()
        row_plain, rr_plain = _eval("tiny_biencoder", seed, Retriever(dense, tau=cfg["train"]["tau"]), test_ex)
        infer_ms = 1000 * (time.perf_counter() - t0) / n_cands
        rows.append(row_plain)
        prior_res = fit(m1_checkpoint, out, cfg, "data/raw/qasper/qasper-train-v0.3.json", subset,
                        qasper_limit=subset or 300)
        prior = prior_res["prior"]
        prior.save(out / "role_prior.json")
        lambda_rows += [{"seed": seed, **{k: v for k, v in r.items() if k in ("lambda", "mrr", "recall@1")}}
                        for r in prior_res["dev_rows"]]
        row_prior, rr_prior = _eval("tiny_biencoder+role_prior", seed,
                                    Retriever(dense, prior, prior.lam, cfg["train"]["tau"]), test_ex, test_roles)
        row_prior["lambda"] = prior.lam
        rows.append(row_prior)
        sig.append({"seed": seed, "comparison": "MRR(role prior) - MRR(plain), test", "lambda": prior.lam,
                    **paired_bootstrap_diff(rr_plain, rr_prior, seed=seed)})
        stats.append({"model": "M2 tiny bi-encoder", "seed": seed, "params": res["params"],
                      "train_time_s": round(res["train_time_s"], 2), "infer_ms_per_item": round(infer_ms, 4),
                      "item": "candidate sentence (incl. query encoding)"})
        if seed == seeds[0]:
            errs = []
            for ex, ranking in zip(test_ex, row_prior["_rankings"], strict=True):
                if ranking[0] not in ex.positives:
                    gold = sorted(ex.positives)[0]
                    errs.append({"paper_id": ex.paper_id, "query": ex.query, "gold": ex.text_of(gold),
                                 "top1": ex.text_of(ranking[0]), "gold_rank": ranking.index(gold) + 1,
                                 "n_candidates": len(ex.candidates)})
            random.Random(seed).shuffle(errs)
            write_jsonl(results_dir("errors") / "m2_errors.jsonl", errs[:30])
            write_json(results_dir() / "m2_role_prior_table.json", prior.table)
    for r in rows:
        r.pop("_rankings", None)
    out_dir = results_dir()
    write_csv(out_dir / "m2_retrieval_runs.csv", rows)
    write_csv(out_dir / "m2_retrieval_summary.csv", summarize_runs(rows, "model", METRICS))
    write_csv(out_dir / "m2_lambda_dev.csv", lambda_rows)
    write_csv(out_dir / "m2_role_prior_bootstrap.csv", sig)
    write_csv(out_dir / "m2_model_stats.csv", stats)
    write_json(out_dir / "m2_data.json", {"test_queries": len(test_ex),
                                          "mean_candidates": float(np.mean([len(e.candidates) for e in test_ex])),
                                          "subset": subset})
    return rows
