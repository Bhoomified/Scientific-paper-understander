"""Train the M4 cross-encoder verifier, calibrate its threshold on dev, evaluate on test.

    python -m papertrace.verification.train --config configs/m4_tiny.yaml [--subset 300]
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_csv, write_json
from papertrace.common.logging import get_logger
from papertrace.common.metrics import auroc, balanced_accuracy, binary_f1
from papertrace.common.seed import set_seed
from papertrace.common.vocab import build_tokenizer
from papertrace.verification.calibrate import calibrate_threshold
from papertrace.verification.dataset import VerificationExample, build_split, summarize
from papertrace.verification.model import Verifier, build_model, count_parameters, save_checkpoint

log = get_logger(__name__)


def warmup_linear(optimizer, total_steps: int, warmup_ratio: float):
    warmup = max(1, int(total_steps * warmup_ratio))
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))


def verification_report(examples: Sequence[VerificationExample], scores: Sequence[float], threshold: float) -> dict:
    """Balanced accuracy, F1 (supported class), AUROC and accuracy per error type."""
    y = np.array([e.label for e in examples])
    s = np.asarray(scores, dtype=float)
    pred = (s >= threshold).astype(int)
    per_type: dict[str, list[bool]] = defaultdict(list)
    for e, p in zip(examples, pred, strict=True):
        per_type[e.error_type].append(bool(p == e.label))
    return {"balanced_accuracy": balanced_accuracy(y, pred), "f1": binary_f1(y, pred), "auroc": auroc(y, s),
            "accuracy": float(np.mean(pred == y)), "threshold": threshold, "n": int(len(y)),
            "per_type_accuracy": {k: float(np.mean(v)) for k, v in sorted(per_type.items())},
            "per_type_n": {k: len(v) for k, v in sorted(per_type.items())}}


def _batch_loss(model, tokenizer, batch, max_len, loss_fn):
    enc = tokenizer([e.claim for e in batch], [e.evidence for e in batch], max_length=max_len)
    logits = model(enc["input_ids"], enc["attention_mask"])
    return loss_fn(logits, torch.tensor([e.label for e in batch]))


def train(cfg: dict, subset: int | None = None, seed: int | None = None, output_dir: str | Path | None = None,
          save: bool = True) -> dict:
    seed = cfg.get("seed", 0) if seed is None else seed
    set_seed(seed)
    m, t = cfg["model"], cfg["train"]
    train_ex = build_split(cfg["data"], "train", seed, subset)
    dev_ex = build_split(cfg["data"], "dev", seed, subset)
    test_ex = build_split(cfg["data"], "test", seed, subset) if cfg["data"].get("evaluate_test", True) else []
    log.info("train %s | dev %s", summarize(train_ex), summarize(dev_ex))
    tokenizer = build_tokenizer(cfg["mode"], (x for e in train_ex for x in (e.claim, e.evidence)), m.get("pretrained"),
                                m["max_length"], m.get("min_freq", 2), m.get("max_vocab", 30000))
    model = build_model(cfg, len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=float(t.get("label_smoothing", 0.1)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(t["lr"]), weight_decay=float(t.get("weight_decay", 0.01)))
    steps = t["epochs"] * ((len(train_ex) + t["batch_size"] - 1) // t["batch_size"])
    scheduler = warmup_linear(optimizer, steps, t.get("warmup_ratio", 0.1))
    verifier = Verifier(model, tokenizer, 0.5, m["max_length"], t.get("eval_batch_size", 64))
    history, best, best_state, bad = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        order = list(range(len(train_ex)))
        random.Random(seed * 1000 + epoch).shuffle(order)
        losses = []
        for i in range(0, len(order), t["batch_size"]):
            loss = _batch_loss(model, tokenizer, [train_ex[j] for j in order[i : i + t["batch_size"]]], m["max_length"], loss_fn)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            dev_losses = [_batch_loss(model, tokenizer, dev_ex[i : i + 64], m["max_length"], loss_fn).item()
                          for i in range(0, len(dev_ex), 64)]
        dev_scores = verifier.score_pairs([e.claim for e in dev_ex], [e.evidence for e in dev_ex])
        dev_auc = auroc([e.label for e in dev_ex], dev_scores)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "dev_loss": float(np.mean(dev_losses)), "dev_auroc": dev_auc}
        history.append(row)
        log.info("epoch %d train_loss %.4f dev_loss %.4f dev_auroc %.4f", epoch, row["train_loss"], row["dev_loss"], dev_auc)
        if dev_auc > best:
            best, best_state, bad = dev_auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= t.get("patience", 2):
                log.info("early stopping after epoch %d", epoch)
                break
    train_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    dev_scores = verifier.score_pairs([e.claim for e in dev_ex], [e.evidence for e in dev_ex])
    threshold, dev_bacc = calibrate_threshold([e.label for e in dev_ex], dev_scores)
    verifier.threshold = threshold
    result = {"seed": seed, "history": history, "threshold": threshold, "dev_balanced_accuracy": dev_bacc,
              "dev": verification_report(dev_ex, dev_scores, threshold), "params": count_parameters(model),
              "train_time_s": train_time, "n_train": len(train_ex), "verifier": verifier,
              "data_summary": {"train": summarize(train_ex), "dev": summarize(dev_ex), "test": summarize(test_ex)}}
    if test_ex:
        t0 = time.perf_counter()
        test_scores = verifier.score_pairs([e.claim for e in test_ex], [e.evidence for e in test_ex])
        result["infer_ms_per_pair"] = 1000 * (time.perf_counter() - t0) / len(test_ex)
        result["test"] = verification_report(test_ex, test_scores, threshold)
        result["test_examples"], result["test_scores"] = test_ex, test_scores
    out = Path(output_dir) if output_dir else resolve_path(cfg.get("output_dir", "checkpoints/m4"))
    if save:
        save_checkpoint(out, model, tokenizer, cfg, threshold, {"seed": seed, "best_dev_auroc": best,
                                                                "dev_balanced_accuracy": dev_bacc})
        write_csv(out / "history.csv", history)
        result["checkpoint"] = str(out)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the M4 claim verifier")
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = train(cfg, args.subset, args.seed, args.output_dir)
    summary = {k: res[k] for k in ("seed", "params", "train_time_s", "threshold", "dev_balanced_accuracy", "checkpoint")}
    if "test" in res:
        summary["test_balanced_accuracy"] = res["test"]["balanced_accuracy"]
    write_json(Path(res["checkpoint"]) / "summary.json", summary)
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
