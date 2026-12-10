"""Table 1 - M1 on CSAbstruct: majority, TF-IDF+LR, tiny model without and with the context BiLSTM."""

from __future__ import annotations

import random
from collections.abc import Sequence

from experiments._util import CHECKPOINTS, results_dir, summarize_runs, write_curve
from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_csv, write_json, write_jsonl
from papertrace.common.metrics import classification_report
from papertrace.roles.baselines import MajorityBaseline, TfidfLogRegBaseline
from papertrace.roles.dataset import LABELS, load_csabstruct
from papertrace.roles.train import predict_docs, train

METRICS = ["micro_f1", "macro_f1", *[f"f1_{lab}" for lab in LABELS]]


def _row(model: str, seed: int, rep: dict, **extra) -> dict:
    row = {"model": model, "seed": seed, "micro_f1": rep["micro_f1"], "macro_f1": rep["macro_f1"]}
    row.update({f"f1_{lab}": rep["per_class"][lab]["f1"] for lab in LABELS})
    row.update(extra)
    return row


def collect_errors(res: dict, n: int = 30, seed: int = 0) -> list[dict]:
    """Sentence-level test errors of the trained model (with abstract context) for manual inspection."""
    docs = res["test_docs"]
    probs = predict_docs(res["model"], docs, res["tokenizer"], 64)
    errors = []
    for d, pr in zip(docs, probs, strict=True):
        for i, (s, gold) in enumerate(zip(d.sentences, d.labels, strict=True)):
            pred = int(pr[i].argmax())
            if pred != gold:
                errors.append({"abstract_id": d.doc_id, "position": i, "n_sentences": len(d.sentences),
                               "sentence": s, "gold": LABELS[gold], "pred": LABELS[pred],
                               "confidence": round(float(pr[i].max()), 3), "prev": d.sentences[i - 1] if i else ""})
    random.Random(seed).shuffle(errors)
    return errors[:n]


def run(seeds: Sequence[int], subset: int | None = None, config: str = "configs/m1_tiny.yaml") -> list[dict]:
    cfg = load_config(config)
    d = cfg["data"]
    train_docs = load_csabstruct(resolve_path(d["train"]), subset)
    test_docs = load_csabstruct(resolve_path(d["test"]), subset)
    gold = [y for doc in test_docs for y in doc.labels]
    rows, stats = [], []
    for seed in seeds:
        rows.append(_row("majority", seed, classification_report(gold, MajorityBaseline().fit(train_docs).predict(test_docs), LABELS)))
        rows.append(_row("tfidf_lr", seed, classification_report(gold, TfidfLogRegBaseline(seed).fit(train_docs).predict(test_docs), LABELS)))
        for variant, use_ctx in (("tiny_no_context", False), ("tiny_context", True)):
            vcfg = {**cfg, "model": {**cfg["model"], "use_context": use_ctx}}
            out = CHECKPOINTS / ("m1_tiny" if (use_ctx and seed == seeds[0]) else f"runs/m1_{variant}_seed{seed}")
            res = train(vcfg, subset, seed, out)
            rows.append(_row(variant, seed, res["test"], dev_macro_f1=res["dev"]["macro_f1"], epochs=len(res["history"])))
            stats.append({"model": f"M1 {variant}", "seed": seed, "params": res["params"],
                          "train_time_s": round(res["train_time_s"], 2),
                          "infer_ms_per_item": round(res["infer_ms_per_sentence"], 4), "item": "sentence"})
            write_curve(f"m1_{variant}_seed{seed}", res["history"])
            if seed == seeds[0]:
                write_json(results_dir() / f"m1_confusion_{variant}.json",
                           {"labels": LABELS, "matrix": res["test"]["confusion_matrix"]})
                if use_ctx:
                    write_jsonl(results_dir("errors") / "m1_errors.jsonl", collect_errors(res))
    out = results_dir()
    write_csv(out / "m1_roles_runs.csv", rows)
    write_csv(out / "m1_roles_summary.csv", summarize_runs(rows, "model", METRICS))
    write_csv(out / "m1_model_stats.csv", stats)
    write_json(out / "m1_data.json", {"train_abstracts": len(train_docs), "test_abstracts": len(test_docs),
                                      "test_sentences": len(gold), "subset": subset})
    return rows
