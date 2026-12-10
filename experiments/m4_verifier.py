"""Table 3 - M4 proxy on SciTLDR-A synthetic errors: lexical overlap, TF-IDF pair LR, tiny cross-encoder."""

from __future__ import annotations

import random
from collections.abc import Sequence

from experiments._util import CHECKPOINTS, results_dir, summarize_runs, write_curve
from papertrace.common.config import load_config
from papertrace.common.io import write_csv, write_json, write_jsonl
from papertrace.common.stats import mcnemar
from papertrace.verification.baselines import LexicalOverlapVerifier, TfidfPairVerifier
from papertrace.verification.dataset import build_split, summarize
from papertrace.verification.synthetic import ERROR_TYPES
from papertrace.verification.train import train, verification_report

METRICS = ["balanced_accuracy", "f1", "auroc", *[f"acc_{t}" for t in ("none", *ERROR_TYPES)]]


def _row(model: str, seed: int, rep: dict) -> dict:
    row = {"model": model, "seed": seed, **{k: rep[k] for k in ("balanced_accuracy", "f1", "auroc", "threshold")}}
    row.update({f"acc_{t}": rep["per_type_accuracy"].get(t) for t in ("none", *ERROR_TYPES)})
    return row


def run(seeds: Sequence[int], subset: int | None = None, config: str = "configs/m4_tiny.yaml") -> list[dict]:
    cfg = load_config(config)
    rows, stats, sig = [], [], []
    for seed in seeds:
        tr, dv, te = (build_split(cfg["data"], s, seed, subset) for s in ("train", "dev", "test"))
        tr_c, dv_c, te_c = ([e.claim for e in x] for x in (tr, dv, te))
        tr_e, dv_e, te_e = ([e.evidence for e in x] for x in (tr, dv, te))
        tr_y, dv_y = [e.label for e in tr], [e.label for e in dv]
        lex = LexicalOverlapVerifier()
        lex.calibrate(dv_c, dv_e, dv_y)
        rows.append(_row("lexical_overlap", seed, verification_report(te, lex.score_pairs(te_c, te_e), lex.threshold)))
        tf = TfidfPairVerifier(seed).fit(tr_c, tr_e, tr_y)
        tf.calibrate(dv_c, dv_e, dv_y)
        tf_scores = tf.score_pairs(te_c, te_e)
        rows.append(_row("tfidf_pair_lr", seed, verification_report(te, tf_scores, tf.threshold)))
        out = CHECKPOINTS / ("m4_tiny" if seed == seeds[0] else f"runs/m4_tiny_seed{seed}")
        res = train(cfg, subset, seed, out)
        write_curve(f"m4_tiny_seed{seed}", res["history"])
        rows.append(_row("tiny_cross_encoder", seed, res["test"]))
        stats.append({"model": "M4 tiny cross-encoder", "seed": seed, "params": res["params"],
                      "train_time_s": round(res["train_time_s"], 2),
                      "infer_ms_per_item": round(res["infer_ms_per_pair"], 4), "item": "claim-evidence pair"})
        m4_ok = [(s >= res["threshold"]) == bool(e.label) for s, e in zip(res["test_scores"], te, strict=True)]
        tf_ok = [(s >= tf.threshold) == bool(e.label) for s, e in zip(tf_scores, te, strict=True)]
        sig.append({"seed": seed, "comparison": "tiny_cross_encoder vs tfidf_pair_lr (McNemar, test)",
                    **mcnemar(tf_ok, m4_ok)})
        if seed == seeds[0]:
            write_json(out / "lexical_threshold.json", {"threshold": lex.threshold, "calibrated_on": "dev"})
            write_json(results_dir() / "m4_data.json", {s: summarize(x) for s, x in (("train", tr), ("dev", dv), ("test", te))})
            errs = [{"claim": e.claim, "evidence": e.evidence[:600], "label": e.label, "error_type": e.error_type,
                     "score": round(s, 4), "threshold": round(res["threshold"], 4)}
                    for e, s, ok in zip(te, res["test_scores"], m4_ok, strict=True) if not ok]
            random.Random(seed).shuffle(errs)
            write_jsonl(results_dir("errors") / "m4_errors.jsonl", errs[:30])
    out_dir = results_dir()
    write_csv(out_dir / "m4_verifier_runs.csv", rows)
    write_csv(out_dir / "m4_verifier_summary.csv", summarize_runs(rows, "model", METRICS))
    write_csv(out_dir / "m4_mcnemar.csv", sig)
    write_csv(out_dir / "m4_model_stats.csv", stats)
    return rows
