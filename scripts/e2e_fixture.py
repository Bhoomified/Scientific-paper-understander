"""Prepare the server config for the Playwright tests.

When ``checkpoints/m1_tiny`` exists the tests use it. Otherwise (as on CI, which downloads no data) this trains a
tiny M1 on a handful of made-up abstracts in a few seconds, so the M1 live demo runs a real, if tiny, model.
Writes a pipeline config that points at the checkpoint and prints nothing else.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = {
    "background": ["Neural models are widely used for text tasks.", "Prior work studies parsing of documents."],
    "objective": ["In this paper we aim to improve summary faithfulness.", "Our goal is to verify claims."],
    "method": ["We train a bidirectional LSTM encoder with dropout.", "We use a contrastive loss with negatives."],
    "result": ["Our model improves accuracy by a wide margin.", "Results show large gains on two benchmarks."],
    "other": ["Code is available online.", "Copyright 2020 the authors."],
}


def fixture_checkpoint(out: Path) -> Path:
    from papertrace.roles.train import train

    data = out / "csabstruct"
    data.mkdir(parents=True, exist_ok=True)
    for split, n in (("train", 24), ("dev", 6)):
        rng = random.Random(split)
        with (data / f"{split}.jsonl").open("w") as fh:
            for i in range(n):
                labels = [lab for lab in SENTENCES if lab != "other" or i % 2 == 0]
                fh.write(json.dumps({"abstract_id": i, "labels": labels,
                                     "sentences": [rng.choice(SENTENCES[lab]) for lab in labels]}) + "\n")
    cfg = {"mode": "tiny", "seed": 0,
           "data": {"train": str(data / "train.jsonl"), "dev": str(data / "dev.jsonl"), "test": None},
           "model": {"use_context": True, "embed_dim": 16, "encoder_hidden": 16, "context_hidden": 16, "dropout": 0.0,
                     "max_sentence_tokens": 16, "min_freq": 1},
           "train": {"epochs": 3, "batch_size": 4, "lr_encoder": 0.01, "lr_head": 0.01, "warmup_ratio": 0.1, "patience": 5}}
    ckpt = out / "m1_fixture"
    train(cfg, output_dir=ckpt)
    return ckpt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="directory for the config (and the fixture checkpoint, if needed)")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    real = ROOT / "checkpoints" / "m1_tiny"
    ckpt = real if (real / "model.pt").is_file() else fixture_checkpoint(args.out)
    config = {"_base": str(ROOT / "configs" / "pipeline.yaml"), "roles": {"checkpoint": str(ckpt)}}
    (args.out / "pipeline.yaml").write_text(yaml.safe_dump(config))
    return 0


if __name__ == "__main__":
    sys.exit(main())
