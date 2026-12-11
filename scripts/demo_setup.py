#!/usr/bin/env python
"""Prepare everything ``make demo`` needs, skipping what is already there.

1. the datasets (``make data``) if ``data/raw`` is missing them,
2. the tiny M1/M2/M4 checkpoints (``make train-tiny``) if any is missing,
3. the sample papers (``make samples``; skipped when offline),
4. the web app's npm packages (``npm ci``) if ``web/node_modules`` is missing.

    python scripts/demo_setup.py [--subset N]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = {"csabstruct": "data/raw/csabstruct/train.jsonl", "scitldr": "data/raw/scitldr/AIC/train.jsonl"}
CHECKPOINTS = ["checkpoints/m1_tiny/model.pt", "checkpoints/m2_tiny/model.pt", "checkpoints/m4_tiny/model.pt",
               "checkpoints/m2_tiny/role_prior.json"]


def run(cmd: list[str], what: str, cwd: Path = ROOT) -> None:
    print(f"\n==> {what}\n    {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", type=int, default=None, help="train on a subset for a quicker first start")
    args = ap.parse_args(argv)
    py = sys.executable
    make = shutil.which("make") or "make"
    missing_data = [k for k, rel in DATA.items() if not (ROOT / rel).is_file()]
    if missing_data:
        run([make, "data", f"PYTHON={py}"], f"downloading datasets ({', '.join(missing_data)} missing)")
    else:
        print("ok  datasets present")
    missing_ckpt = [c for c in CHECKPOINTS if not (ROOT / c).is_file()]
    if missing_ckpt:
        subset = [f"SUBSET={args.subset}"] if args.subset else []
        run([make, "train-tiny", f"PYTHON={py}", *subset],
            "training the tiny models on CPU (about 25 minutes the first time; SUBSET=2000 is quicker but weaker)")
    else:
        print("ok  tiny checkpoints present")
    try:
        run([py, "scripts/download_samples.py"], "sample papers")
    except subprocess.CalledProcessError:
        print("warn  could not download the sample papers; the bundled one still works")
    if not (ROOT / "web" / "node_modules").is_dir():
        npm = shutil.which("npm")
        if npm is None:
            print("error  Node.js is needed to build the web app: install it (macOS: brew install node) and rerun")
            return 1
        run([npm, "ci"], "installing the web app's packages", cwd=ROOT / "web")
    else:
        print("ok  web packages installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
