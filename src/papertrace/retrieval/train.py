"""Train the M2 bi-encoder with InfoNCE (in-batch negatives + one BM25 hard negative per query).

    python -m papertrace.retrieval.train --config configs/m2_tiny.yaml [--subset 300]
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_csv, write_json
from papertrace.common.logging import get_logger
from papertrace.common.metrics import retrieval_report
from papertrace.common.seed import set_seed
from papertrace.common.vocab import build_tokenizer
from papertrace.retrieval.dataset import RetrievalExample, load_examples, positive_texts
from papertrace.retrieval.model import BiEncoder, build_model, count_parameters, info_nce, save_checkpoint
from papertrace.retrieval.negatives import mine_hard_negatives

log = get_logger(__name__)


def warmup_linear(optimizer, total_steps: int, warmup_ratio: float):
    warmup = max(1, int(total_steps * warmup_ratio))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))


def rank_example(scores: np.ndarray, ex: RetrievalExample) -> list[str]:
    return [ex.cand_ids[i] for i in np.argsort(-scores, kind="stable")]


def evaluate_scorer(score_fn, examples: Sequence[RetrievalExample], ks=(1, 3, 5, 10)) -> dict:
    """``score_fn(example) -> np.ndarray`` over the example's candidates."""
    rankings = [rank_example(np.asarray(score_fn(ex)), ex) for ex in examples]
    rep = retrieval_report(rankings, [ex.positives for ex in examples], ks)
    rep["rankings"] = rankings
    return rep


@torch.no_grad()
def dense_score_fn(model: BiEncoder, tokenizer, max_tokens: int):
    def fn(ex: RetrievalExample) -> np.ndarray:
        q = model.encode([ex.query], tokenizer, max_tokens)
        c = model.encode(ex.candidates, tokenizer, max_tokens)
        return (c @ q[0]).numpy()

    return fn


def _batch_loss(model, tokenizer, queries, positives, hards, max_tokens, tau):
    q = tokenizer(queries, max_length=max_tokens)
    p = tokenizer(positives, max_length=max_tokens)
    eq, ep = model(q["input_ids"], q["attention_mask"]), model(p["input_ids"], p["attention_mask"])
    eh = None
    hards = [h for h in hards if h is not None]
    if hards:
        h = tokenizer(hards, max_length=max_tokens)
        eh = model(h["input_ids"], h["attention_mask"])
    return info_nce(eq, ep, eh, tau)


@torch.no_grad()
def dev_loss(model, tokenizer, examples, hards, cfg) -> float:
    model.eval()
    t, m = cfg["train"], cfg["model"]
    pos = positive_texts(examples)
    losses = []
    for i in range(0, len(examples), t["batch_size"]):
        sl = slice(i, i + t["batch_size"])
        if len(pos[sl]) < 2:
            continue
        losses.append(_batch_loss(model, tokenizer, [e.query for e in examples[sl]], pos[sl], hards[sl],
                                  m["max_tokens"], t["tau"]).item())
    return float(np.mean(losses)) if losses else float("nan")


def train(cfg: dict, subset: int | None = None, seed: int | None = None, output_dir: str | Path | None = None,
          save: bool = True) -> dict:
    seed = cfg.get("seed", 0) if seed is None else seed
    set_seed(seed)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    train_ex = load_examples(d["source"], resolve_path(d["train"]), subset)
    dev_ex = load_examples(d["source"], resolve_path(d["dev"]), subset)
    texts = [e.query for e in train_ex] + [c for e in train_ex for c in e.candidates]
    tokenizer = build_tokenizer(cfg["mode"], texts, m.get("pretrained"), m["max_tokens"], m.get("min_freq", 2),
                                m.get("max_vocab", 30000))
    model = build_model(cfg, len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None)
    train_hard = mine_hard_negatives(train_ex, seed) if t.get("hard_negatives", True) else [None] * len(train_ex)
    dev_hard = mine_hard_negatives(dev_ex, seed)
    train_pos = positive_texts(train_ex)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 0.01)))
    steps = t["epochs"] * ((len(train_ex) + t["batch_size"] - 1) // t["batch_size"])
    scheduler = warmup_linear(optimizer, steps, t.get("warmup_ratio", 0.1))
    history, best, best_state, bad = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        order = list(range(len(train_ex)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        losses = []
        for i in range(0, len(order), t["batch_size"]):
            idx = order[i : i + t["batch_size"]]
            if len(idx) < 2:
                continue
            loss = _batch_loss(model, tokenizer, [train_ex[j].query for j in idx], [train_pos[j] for j in idx],
                               [train_hard[j] for j in idx], m["max_tokens"], t["tau"])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        dev = evaluate_scorer(dense_score_fn(model, tokenizer, m["max_tokens"]), dev_ex)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_loss": dev_loss(model, tokenizer, dev_ex, dev_hard, cfg),
               "dev_mrr": dev["mrr"], "dev_recall@1": dev["recall@1"]}
        history.append(row)
        log.info("epoch %d train_loss %.4f dev_loss %.4f dev_mrr %.4f", epoch, row["train_loss"], row["dev_loss"], dev["mrr"])
        if dev["mrr"] > best:
            best, best_state, bad = dev["mrr"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t.get("patience", 2):
                log.info("early stopping after epoch %d", epoch)
                break
    model.load_state_dict(best_state)
    result = {"seed": seed, "history": history, "best_dev_mrr": best, "params": count_parameters(model),
              "train_time_s": time.perf_counter() - start, "model": model, "tokenizer": tokenizer,
              "n_train": len(train_ex)}
    out = Path(output_dir) if output_dir else resolve_path(cfg.get("output_dir", "checkpoints/m2"))
    if save:
        save_checkpoint(out, model, tokenizer, cfg, {"seed": seed, "best_dev_mrr": best})
        write_csv(out / "history.csv", history)
        result["checkpoint"] = str(out)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the M2 dense retriever")
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = train(cfg, args.subset, args.seed, args.output_dir)
    summary = {k: res[k] for k in ("seed", "params", "train_time_s", "best_dev_mrr", "checkpoint")}
    write_json(Path(res["checkpoint"]) / "summary.json", summary)
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
