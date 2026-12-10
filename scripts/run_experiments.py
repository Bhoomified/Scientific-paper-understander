#!/usr/bin/env python
"""Run the CPU (tiny-mode) experiments of section 6 and write results/*.csv.

    python scripts/run_experiments.py --seeds 0 1 2            # full tiny runs (~1 h on 4 CPU cores)
    python scripts/run_experiments.py --seeds 0 --subset 150   # quick check
    python scripts/run_experiments.py --only m1 m2
Order matters: M2's role prior uses the M1 checkpoint; M3 baselines and the end-to-end run use M2/M4.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import e2e_smoke, m1_roles, m2_retrieval, m3_baselines, m4_verifier  # noqa: E402
from experiments._util import results_dir  # noqa: E402
from papertrace.common.io import read_csv, read_json, write_csv, write_json  # noqa: E402
from papertrace.common.logging import get_logger  # noqa: E402

log = get_logger("run_experiments")
STEPS = ("m1", "m2", "m4", "m3", "e2e")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--subset", type=int, default=None, help="first N items per split (quick runs)")
    ap.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS))
    args = ap.parse_args(argv)
    timings = {}
    for step in STEPS:
        if step not in args.only:
            continue
        t0 = time.perf_counter()
        log.info("=== %s ===", step)
        if step == "m1":
            m1_roles.run(args.seeds, args.subset)
        elif step == "m2":
            m2_retrieval.run(args.seeds, args.subset)
        elif step == "m4":
            m4_verifier.run(args.seeds, args.subset)
        elif step == "m3":
            m3_baselines.run(args.subset)
        elif step == "e2e":
            e2e_smoke.run()
        timings[step] = round(time.perf_counter() - t0, 1)
    out = results_dir()
    stats = []
    for name in ("m1_model_stats.csv", "m2_model_stats.csv", "m4_model_stats.csv"):
        if (out / name).exists():
            stats += read_csv(out / name)
    if stats:
        write_csv(out / "model_stats.csv", stats)
    info_path = out / f"run_info{'_subset' if args.subset else ''}.json"
    info = read_json(info_path) if info_path.exists() else {}
    if info.get("seeds") != args.seeds or info.get("subset") != args.subset:
        info = {}  # a different configuration: start a fresh record
    wall = {**info.get("wall_time_s", {}), **timings}
    write_json(info_path, {"seeds": args.seeds, "subset": args.subset, "steps": [s for s in STEPS if s in wall],
                           "wall_time_s": wall})
    log.info("finished: %s", timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
