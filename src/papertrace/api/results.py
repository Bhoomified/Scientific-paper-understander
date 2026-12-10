"""Evaluation tables for the dashboard, read from ``results/`` (written by ``scripts/make_figures.py``).

Tables come from ``results/tables/*.md`` (generated from ``results/*.csv``); chart series come straight from the
summary CSVs. Nothing is typed in here.
"""

from __future__ import annotations

import re
from pathlib import Path

from papertrace.common.config import PROJECT_ROOT
from papertrace.common.io import read_csv, read_json
from papertrace.common.results import EVAL_CARDS, EXTRA_TABLES, MODEL_NAMES

RESULTS_DIR = PROJECT_ROOT / "results"
_BOLD = re.compile(r"\*\*(.+?)\*\*")


def parse_markdown_table(text: str) -> dict:
    """``{"caption", "columns", "rows", "notes"}`` from one generated markdown table file."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    table = [ln for ln in lines if ln.startswith("|")]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in table if not re.match(r"^\|[\s|:-]+\|$", ln)]
    first = next((i for i, ln in enumerate(lines) if ln.startswith("|")), len(lines))
    last = max((i for i, ln in enumerate(lines) if ln.startswith("|")), default=len(lines) - 1)
    caption = " ".join(ln for ln in lines[:first] if ln.strip())
    notes = [ln for ln in lines[last + 1:] if ln.strip()]
    clean = lambda s: _BOLD.sub(r"\1", s).replace("`", "")  # noqa: E731
    return {"caption": clean(caption), "columns": rows[0] if rows else [], "rows": rows[1:],
            "notes": [clean(n) for n in notes]}


def _num(v) -> float | None:
    try:
        return round(float(v), 4)
    except (TypeError, ValueError):
        return None


def chart_series(csv_path: Path, metrics: list[tuple[str, str]]) -> list[dict]:
    out = []
    for row in read_csv(csv_path):
        values = {}
        for key, _ in metrics:
            mean = _num(row.get(f"{key}_mean", row.get(key)))
            if mean is not None:
                values[key] = {"mean": mean, "std": _num(row.get(f"{key}_std")) or 0.0}
        out.append({"model": row["model"], "label": MODEL_NAMES.get(row["model"], row["model"]), "values": values})
    return out


def load_results(root: Path = RESULTS_DIR) -> dict:
    tables_dir, figures_dir = root / "tables", root / "figures"
    cards = []
    for spec in EVAL_CARDS:
        table_path, csv_path = tables_dir / f"{spec['table']}.md", root / spec["csv"]
        if not table_path.is_file() or not csv_path.is_file():
            continue
        cards.append({"key": spec["key"], "title": spec["title"],
                      "table": parse_markdown_table(table_path.read_text(encoding="utf-8")),
                      "metrics": [{"key": k, "label": label} for k, label in spec["metrics"]],
                      "series": chart_series(csv_path, spec["metrics"])})
    extra = [{"key": name, "table": parse_markdown_table((tables_dir / f"{name}.md").read_text(encoding="utf-8"))}
             for name in EXTRA_TABLES if (tables_dir / f"{name}.md").is_file()]
    run_info = read_json(root / "run_info.json") if (root / "run_info.json").is_file() else {}
    figures = sorted(p.name for p in figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    return {"cards": cards, "extra_tables": extra, "figures": figures, "run_info": run_info,
            "label": "Tiny CPU models trained in this repository; the full models are planned (GPU)."}
