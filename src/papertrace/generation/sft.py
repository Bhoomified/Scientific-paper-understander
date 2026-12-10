"""Supervised fine-tuning of M3 with QLoRA; loss on target tokens only (prompt tokens are -100).

    python -m papertrace.generation.sft --config configs/m3_full.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from papertrace.common.config import load_config, resolve_path
from papertrace.common.io import read_jsonl
from papertrace.common.logging import get_logger
from papertrace.common.seed import set_seed
from papertrace.generation.prompts import SYSTEM_PROMPT

log = get_logger(__name__)
IGNORE_INDEX = -100


def _prompt_ids(tokenizer, prompt: str, system: str = SYSTEM_PROMPT) -> list[int]:
    """Chat-formatted prompt ending with the assistant header (thinking disabled for Qwen3)."""
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        try:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tokenizer(text, add_special_tokens=False)["input_ids"]
    return tokenizer(f"{system}\n\n{prompt}\n\n", add_special_tokens=False)["input_ids"]


def build_features(tokenizer, prompt: str, target: str, max_length: int = 4096,
                   head_tokens: int = 256) -> dict[str, list[int]]:
    """Tokenise one example; prompt positions get label -100 so only the target contributes to the loss.

    If too long, the target is kept (up to half the budget) and the middle of the prompt is removed,
    preserving its first ``head_tokens`` (instructions) and its end (the request and schema).
    """
    p_ids = _prompt_ids(tokenizer, prompt)
    t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        t_ids = t_ids + [tokenizer.eos_token_id]
    t_ids = t_ids[: max_length // 2]
    budget = max_length - len(t_ids)
    if len(p_ids) > budget:
        head = min(head_tokens, budget // 2)
        p_ids = p_ids[:head] + p_ids[len(p_ids) - (budget - head):]
    input_ids = p_ids + t_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids),
            "labels": [IGNORE_INDEX] * len(p_ids) + list(t_ids)}


class CausalLMCollator:
    """Right-pad ``input_ids`` with the pad id and ``labels`` with -100."""

    def __init__(self, pad_token_id: int):
        self.pad = pad_token_id

    def __call__(self, features: Sequence[dict]) -> dict[str, torch.Tensor]:
        width = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            n = width - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad] * n)
            batch["attention_mask"].append(f["attention_mask"] + [0] * n)
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * n)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


def target_only_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Next-token cross-entropy ignoring -100 labels (what HF causal LMs compute internally)."""
    shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)
    return torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=IGNORE_INDEX)


def train_qlora(cfg: dict) -> Path:  # pragma: no cover - requires a GPU, bitsandbytes and model downloads
    """QLoRA: 4-bit NF4 base model, LoRA on attention and MLP projections, paged 8-bit AdamW."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    set_seed(cfg.get("seed", 0))
    m, lcfg, t = cfg["model"], cfg["lora"], cfg["train"]
    tok = AutoTokenizer.from_pretrained(m["pretrained"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    model = AutoModelForCausalLM.from_pretrained(m["pretrained"], quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
                                             target_modules=lcfg["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def load(split):
        rows = read_jsonl(resolve_path(cfg["data"][split]))
        return [build_features(tok, r["prompt"], r["target"], m["max_length"]) for r in rows]

    train_ds, dev_ds = load("train"), load("dev")
    out = resolve_path(cfg.get("output_dir", "checkpoints/m3_qlora"))
    args = TrainingArguments(
        output_dir=str(out), per_device_train_batch_size=t["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["grad_accum"], learning_rate=float(t["lr"]), lr_scheduler_type="cosine",
        warmup_ratio=t["warmup_ratio"], num_train_epochs=t["epochs"], optim="paged_adamw_8bit",
        gradient_checkpointing=True, bf16=torch.cuda.is_bf16_supported(), fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, report_to="none",
        load_best_model_at_end=True, metric_for_best_model="eval_loss", seed=cfg.get("seed", 0))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=CausalLMCollator(tok.pad_token_id))
    trainer.train()
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    log.info("saved LoRA adapter to %s", out / "adapter")
    return out / "adapter"


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin CLI
    ap = argparse.ArgumentParser(description="QLoRA fine-tuning of the M3 generator")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("QLoRA training needs a CUDA GPU (see notebooks/colab_full_training.ipynb)")
    train_qlora(load_config(args.config, args.set))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
