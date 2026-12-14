"""Train the M1 role classifier.

    python -m papertrace.roles.train --config configs/m1_tiny.yaml [--subset 200] [--seed 1]
"""

from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import nn

from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import write_csv, write_json
from papertrace.common.logging import get_logger
from papertrace.common.metrics import classification_report
from papertrace.common.seed import set_seed
from papertrace.common.vocab import build_tokenizer
from papertrace.roles.dataset import (
    LABELS,
    Document,
    class_weights,
    collate,
    iterate_batches,
    load_csabstruct,
)
from papertrace.roles.model import RoleClassifier, build_model, count_parameters, save_checkpoint

log = get_logger(__name__)


def warmup_linear(optimizer, total_steps: int, warmup_ratio: float):
    warmup = max(1, int(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.no_grad()
def predict_docs(model: RoleClassifier, docs: list[Document], tokenizer, max_tokens: int,
                 batch_size: int = 32) -> list[np.ndarray]:
    """Per-document arrays of shape (n_sentences, n_labels) with softmax probabilities."""
    model.eval()
    out = []
    for batch in iterate_batches(docs, batch_size):
        b = {k: v.to(next(model.parameters()).device) for k, v in collate(batch, tokenizer, max_tokens).items()}
        probs = torch.softmax(model(b["input_ids"], b["attention_mask"], b["doc_index"]), -1)
        for i, d in enumerate(batch):
            out.append(probs[i, : len(d.sentences)].cpu().numpy())
    return out


@torch.no_grad()
def evaluate(model: RoleClassifier, docs: list[Document], tokenizer, max_tokens: int,
             loss_fn: nn.Module | None = None, batch_size: int = 32) -> dict:
    model.eval()
    gold, pred, losses = [], [], []
    for batch in iterate_batches(docs, batch_size):
        b = {k: v.to(next(model.parameters()).device) for k, v in collate(batch, tokenizer, max_tokens).items()}
        logits = model(b["input_ids"], b["attention_mask"], b["doc_index"])
        if loss_fn is not None:
            losses.append(loss_fn(logits.reshape(-1, logits.size(-1)), b["labels"].reshape(-1)).item())
        mask = b["labels"] != -100
        gold.extend(b["labels"][mask].tolist())
        pred.extend(logits.argmax(-1)[mask].tolist())
    rep = classification_report(gold, pred, LABELS)
    rep["loss"] = float(np.mean(losses)) if losses else None
    rep["gold"], rep["pred"] = gold, pred
    return rep


def train_epoch(model, docs, tokenizer, cfg, optimizer, scheduler, loss_fn, epoch: int, seed: int, scaler=None) -> float:
    model.train()
    t = cfg["train"]
    losses = []
    for batch in iterate_batches(docs, t["batch_size"], shuffle=True, seed=seed * 1000 + epoch):
        b = {k: v.to(next(model.parameters()).device) for k, v in collate(batch, tokenizer, cfg["model"]["max_sentence_tokens"]).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16) if scaler is not None else nullcontext():
            logits = model(b["input_ids"], b["attention_mask"], b["doc_index"])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), b["labels"].reshape(-1))
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:
                scheduler.step()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 1.0))
            optimizer.step()
            scheduler.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def make_optimizer(model: RoleClassifier, cfg: dict):
    t = cfg["train"]
    head_ids = {id(p) for p in model.head_parameters()}
    enc = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([
        {"params": enc, "lr": float(t["lr_encoder"])},
        {"params": model.head_parameters(), "lr": float(t["lr_head"])},
    ], weight_decay=float(t.get("weight_decay", 0.01)))


def train(cfg: dict, subset: int | None = None, seed: int | None = None, output_dir: str | Path | None = None,
          save: bool = True) -> dict:
    """Train with early stopping on dev macro-F1; evaluate the best model on test once."""
    seed = cfg.get("seed", 0) if seed is None else seed
    set_seed(seed)
    d = cfg["data"]
    train_docs = load_csabstruct(resolve_path(d["train"]), limit=subset)
    dev_docs = load_csabstruct(resolve_path(d["dev"]), limit=subset)
    test_docs = load_csabstruct(resolve_path(d["test"]), limit=subset) if d.get("test") else []
    m = cfg["model"]
    tokenizer = build_tokenizer(cfg["mode"], (s for doc in train_docs for s in doc.sentences), m.get("pretrained"),
                                m["max_sentence_tokens"], m.get("min_freq", 2), m.get("max_vocab", 30000))
    model = build_model(cfg, len(tokenizer.vocab) if hasattr(tokenizer, "vocab") else None, len(LABELS))
    t = cfg["train"]
    device = torch.device(t.get("device", "cpu"))
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_docs).to(device), ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and t.get("amp", False) else None
    steps = t["epochs"] * ((len(train_docs) + t["batch_size"] - 1) // t["batch_size"])
    optimizer = make_optimizer(model, cfg)
    scheduler = warmup_linear(optimizer, steps, t.get("warmup_ratio", 0.1))
    history, best, best_state, bad_epochs = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        train_loss = train_epoch(model, train_docs, tokenizer, cfg, optimizer, scheduler, loss_fn, epoch, seed, scaler)
        dev = evaluate(model, dev_docs, tokenizer, m["max_sentence_tokens"], loss_fn, batch_size=t.get("eval_batch_size", 32))
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_loss": dev["loss"], "dev_macro_f1": dev["macro_f1"]})
        log.info("epoch %d train_loss %.4f dev_loss %.4f dev_macro_f1 %.4f", epoch, train_loss, dev["loss"],
                 dev["macro_f1"])
        if dev["macro_f1"] > best:
            best, best_state, bad_epochs = dev["macro_f1"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad_epochs += 1
            if bad_epochs >= t.get("patience", 2):
                log.info("early stopping after epoch %d", epoch)
                break
    train_time = time.perf_counter() - start
    model.load_state_dict(best_state)
    dev = evaluate(model, dev_docs, tokenizer, m["max_sentence_tokens"], loss_fn, batch_size=t.get("eval_batch_size", 32))
    result = {"seed": seed, "history": history, "dev": dev, "params": count_parameters(model),
              "train_time_s": train_time, "n_train_docs": len(train_docs), "device": str(device)}
    if test_docs:
        n_sent = sum(len(doc.sentences) for doc in test_docs)
        t0 = time.perf_counter()
        result["test"] = evaluate(model, test_docs, tokenizer, m["max_sentence_tokens"], loss_fn, batch_size=t.get("eval_batch_size", 32))
        result["infer_ms_per_sentence"] = 1000 * (time.perf_counter() - t0) / max(1, n_sent)
        result["test_docs"] = test_docs
    result["model"], result["tokenizer"] = model, tokenizer
    out = Path(output_dir) if output_dir else resolve_path(cfg.get("output_dir", "checkpoints/m1"))
    if save:
        save_checkpoint(out, model, tokenizer, cfg, LABELS, {"seed": seed, "best_dev_macro_f1": best})
        write_csv(out / "history.csv", history)
        result["checkpoint"] = str(out)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the M1 role classifier")
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset", type=int, default=None, help="use only the first N abstracts per split")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. model.use_context=false")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    res = train(cfg, args.subset, args.seed, args.output_dir)
    summary = {k: res[k] for k in ("seed", "params", "train_time_s", "checkpoint")}
    summary["dev_macro_f1"] = res["dev"]["macro_f1"]
    if "test" in res:
        summary["test_macro_f1"] = res["test"]["macro_f1"]
    write_json(Path(res["checkpoint"]) / "summary.json", summary)
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
