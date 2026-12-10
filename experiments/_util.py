"""Helpers shared by the experiment scripts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from papertrace.common.config import PROJECT_ROOT
from papertrace.common.io import ensure_dir, write_csv
from papertrace.common.stats import mean_std

RESULTS = PROJECT_ROOT / "results"
CHECKPOINTS = PROJECT_ROOT / "checkpoints"


def results_dir(sub: str = "") -> Path:
    return ensure_dir(RESULTS / sub) if sub else ensure_dir(RESULTS)


def summarize_runs(rows: Sequence[dict], group_key: str, metrics: Sequence[str]) -> list[dict]:
    """Mean and sample std over seeds for each group (e.g. each model)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r[group_key]].append(r)
    out = []
    for g, rs in groups.items():
        row = {group_key: g, "n_seeds": len(rs)}
        for m in metrics:
            vals = [float(r[m]) for r in rs if r.get(m) not in (None, "")]
            if vals:
                row[f"{m}_mean"], row[f"{m}_std"] = mean_std(vals)
        out.append(row)
    return out


def write_curve(name: str, history: Sequence[dict]) -> Path:
    return write_csv(results_dir("curves") / f"{name}.csv", history)
