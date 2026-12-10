#!/usr/bin/env python
"""Build every results table and figure from results/*.csv (nothing is typed in by hand).

Writes results/tables/*.md and results/figures/*.png, and replaces the blocks between
``<!-- RESULTS:name -->`` and ``<!-- /RESULTS:name -->`` in README.md and docs/REPORT.md.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from papertrace.common.io import read_csv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TABLES, FIGS = RES / "tables", RES / "figures"
# Reference categorical palette (light mode), slots in fixed order; text in neutral inks.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

MODEL_NAMES = {
    "majority": "Majority class", "tfidf_lr": "TF-IDF + LR", "tiny_no_context": "Tiny M1 (no context BiLSTM)",
    "tiny_context": "Tiny M1 (with context BiLSTM)", "bm25": "BM25", "dense": "Tiny M2 bi-encoder", "dense+role_prior": "Tiny M2 + role prior (M1)", "tfidf": "TF-IDF cosine",
    "untuned_encoder": "Untuned tiny encoder", "tiny_biencoder": "Tiny M2 bi-encoder",
    "tiny_biencoder+role_prior": "Tiny M2 + role prior (M1)", "lexical_overlap": "Lexical overlap",
    "tfidf_pair_lr": "TF-IDF pair features + LR", "tiny_cross_encoder": "Tiny M4 cross-encoder",
    "lead_1": "Lead-1 sentence", "extractive_m2": "Extractive via M2",
}


def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="x" if ax.get_xlabel() else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _pm(row: dict, key: str, digits: int = 3) -> str:
    m, s = row.get(f"{key}_mean"), row.get(f"{key}_std")
    if m in (None, ""):
        return "–"
    return f"{float(m):.{digits}f} ± {float(s):.{digits}f}"


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _n_seeds(rows) -> str:
    return "/".join(sorted({r["n_seeds"] for r in rows}))


def table_m1() -> str | None:
    p = RES / "m1_roles_summary.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    labels = ["background", "objective", "method", "result", "other"]
    body = [[MODEL_NAMES.get(r["model"], r["model"]), _pm(r, "micro_f1"), _pm(r, "macro_f1"),
             *[_pm(r, f"f1_{lab}", 2) for lab in labels]] for r in rows]
    data = json.loads((RES / "m1_data.json").read_text())
    return (f"**M1 on CSAbstruct test** ({data['test_abstracts']} abstracts, {data['test_sentences']} sentences; "
            f"mean ± std over {_n_seeds(rows)} seeds)\n\n"
            + _md_table(["Model", "Micro-F1", "Macro-F1", *[f"F1 {lab}" for lab in labels]], body))


def table_m2() -> str | None:
    p = RES / "m2_retrieval_summary.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    body = [[MODEL_NAMES.get(r["model"], r["model"]), *[_pm(r, k) for k in ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")]]
            for r in rows]
    data = json.loads((RES / "m2_data.json").read_text())
    boot = read_csv(RES / "m2_role_prior_bootstrap.csv")
    lam = ", ".join(f"{float(b['lambda']):g}" for b in boot)
    ci = "; ".join(f"seed {b['seed']}: {float(b['mean_diff']):+.4f} [{float(b['ci_low']):+.4f}, {float(b['ci_high']):+.4f}]"
                   for b in boot)
    return (f"**M2 proxy on SciTLDR-AIC test** ({data['test_queries']} queries = gold TLDRs; positive = oracle "
            f"sentence; {data['mean_candidates']:.1f} candidate sentences per paper on average; mean ± std over "
            f"{_n_seeds(rows)} seeds)\n\n"
            + _md_table(["Model", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR"], body)
            + f"\nDev-tuned λ per seed: {lam}. Paired bootstrap 95% CI of the MRR difference (role prior − plain), "
              f"test: {ci}.\n")


def table_m4() -> str | None:
    p = RES / "m4_verifier_summary.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    types = ["none", "number", "entity", "negation", "comparative", "unrelated"]
    body = [[MODEL_NAMES.get(r["model"], r["model"]), _pm(r, "balanced_accuracy"), _pm(r, "f1"), _pm(r, "auroc"),
             *[_pm(r, f"acc_{t}", 2) for t in types]] for r in rows]
    data = json.loads((RES / "m4_data.json").read_text())["test"]
    counts = ", ".join(f"{k}: {v}" for k, v in sorted(data["by_type"].items()))
    mc = read_csv(RES / "m4_mcnemar.csv")
    mct = "; ".join(f"seed {m['seed']}: b={m['b']}, c={m['c']}, p={float(m['p_value']):.2g}" for m in mc)
    return (f"**M4 proxy on SciTLDR-A test synthetic errors** ({data['n']} pairs; {counts}; mean ± std over "
            f"{_n_seeds(rows)} seeds; thresholds calibrated on dev)\n\n"
            + _md_table(["Model", "Balanced acc.", "F1 (supported)", "AUROC",
                         *[f"Acc. {'supported' if t == 'none' else t}" for t in types]], body)
            + f"\nMcNemar, tiny cross-encoder vs TF-IDF pair LR on test (b = only TF-IDF correct, c = only M4 correct): {mct}.\n")


def table_m3() -> str | None:
    p = RES / "m3_baselines_rouge.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    body = [[MODEL_NAMES.get(r["model"], r["model"]), *[f"{100 * float(r[k]):.2f}" for k in
             ("rouge1_max", "rouge2_max", "rougeL_max", "rouge1_mean", "rouge2_mean", "rougeL_mean")]] for r in rows]
    return (f"**M3 baselines on SciTLDR-A test** ({rows[0]['n_papers']} papers; ROUGE F1 × 100, best-matching "
            "reference (max) and averaged over references (mean))\n\n"
            + _md_table(["Model", "R-1 max", "R-2 max", "R-L max", "R-1 mean", "R-2 mean", "R-L mean"], body))


def table_e2e() -> str | None:
    p = RES / "e2e_smoke.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    meta = json.loads((RES / "e2e_meta.json").read_text())
    body = [[r["paper"], r["n_paragraphs"], r["claims_shown"], r["claims_withheld"], r["tldr_verified"],
             *[f"{float(r[f'ms_{k}']):.0f}" for k in ("parse", "roles", "retrieve", "generate", "verify", "total")]]
            for r in rows]
    return (f"**End-to-end smoke run** ({meta['source']}; generator: {meta['components']['generator']}; "
            f"retriever: {meta['components']['retriever']}; verifier: {meta['components']['verifier']}; CPU)\n\n"
            + _md_table(["Paper", "Paragraphs", "Claims shown", "Withheld", "TLDR verified", "Parse ms", "Roles ms",
                         "Retrieve ms", "Generate ms", "Verify ms", "Total ms"], body))


def table_data() -> str | None:
    p = RES / "data_stats.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    keys: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for r in rows:
        v = float(r["value"])
        keys[(r["dataset"], r["statistic"])][r["split"]] = f"{v:,.0f}" if v.is_integer() else f"{v:.3g}"
    body = [[d, stat, *[vals.get(s, "–") for s in ("train", "dev", "test")]] for (d, stat), vals in keys.items()]
    return "**Datasets as loaded (after leakage exclusion)**\n\n" + _md_table(["Dataset", "Statistic", "Train", "Dev",
                                                                                 "Test"], body)


def _paired(runs: list[dict], a: str, b: str, metric: str) -> tuple[float, float, int]:
    """Mean and std over seeds of metric(b) - metric(a), pairing runs by seed."""
    by = {(r["model"], r["seed"]): float(r[metric]) for r in runs}
    diffs = [by[(b, sd)] - by[(a, sd)] for (m, sd) in by if m == b and (a, sd) in by]
    return float(np.mean(diffs)), float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0, len(diffs)


def table_ablation() -> str | None:
    specs = [("m1_roles_runs.csv", "M1", "tiny_no_context", "tiny_context", "macro_f1", "context BiLSTM added"),
             ("m2_retrieval_runs.csv", "M2", "untuned_encoder", "tiny_biencoder", "mrr", "training (vs untuned encoder)"),
             ("m2_retrieval_runs.csv", "M2", "tiny_biencoder", "tiny_biencoder+role_prior", "mrr", "role prior added"),
             ("m2_retrieval_runs.csv", "M2", "tiny_biencoder", "tiny_biencoder+role_prior", "recall@10",
              "role prior added"),
             ("m4_verifier_runs.csv", "M4", "lexical_overlap", "tiny_cross_encoder", "balanced_accuracy",
              "learned cross-encoder (vs lexical overlap)"),
             ("m4_verifier_runs.csv", "M4", "tfidf_pair_lr", "tiny_cross_encoder", "balanced_accuracy",
              "learned cross-encoder (vs TF-IDF pair LR)")]
    body = []
    for fname, model, a, b, metric, what in specs:
        p = RES / fname
        if not p.exists():
            continue
        m, sd, n = _paired(read_csv(p), a, b, metric)
        if n:
            body.append([model, what, metric, f"{m:+.4f} ± {sd:.4f}", str(n)])
    if not body:
        return None
    return ("**Executed ablations** (difference in the test metric, paired by seed; mean ± std over seeds)\n\n"
            + _md_table(["Model", "Change", "Metric", "Δ (with − without)", "Seeds"], body))


def table_qasper() -> str | None:
    p = RES / "m2_qasper_tiny.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    body = [[MODEL_NAMES.get(r["model"], r["model"]), *[f"{float(r[k]):.3f}" for k in
             ("recall@1", "recall@3", "recall@5", "recall@10", "mrr")]] for r in rows]
    b = read_csv(RES / "m2_qasper_tiny_bootstrap.csv")[0]
    return (f"**M2 tiny on QASPER test** ({rows[0]['n_questions']} questions with paragraph evidence; seed-0 M1 and M2 "
            "tiny checkpoints, trained on CSAbstruct and SciTLDR only; λ tuned on SciTLDR dev)\n\n"
            + _md_table(["Model", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR"], body)
            + f"\nPaired bootstrap 95% CI of the per-question Recall@10 difference (role prior − plain, λ = "
              f"{float(b['lambda']):g}): {float(b['mean_diff']):+.4f} [{float(b['ci_low']):+.4f}, "
              f"{float(b['ci_high']):+.4f}]; share of resamples with no gain: {float(b['p_one_sided']):.3f}.\n")


def table_stats() -> str | None:
    p = RES / "model_stats.csv"
    if not p.exists():
        return None
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in read_csv(p):
        groups[r["model"]].append(r)
    body = []
    for name, rs in groups.items():
        t = [float(r["train_time_s"]) for r in rs]
        ms = [float(r["infer_ms_per_item"]) for r in rs]
        body.append([name, f"{int(rs[0]['params']):,}", f"{np.mean(t):.0f} ± {np.std(t, ddof=1) if len(t) > 1 else 0:.0f}",
                     f"{np.mean(ms):.3f}", rs[0]["item"]])
    return ("**Model size and cost** (CPU, 4 cores; mean ± std over seeds)\n\n"
            + _md_table(["Model", "Parameters", "Train time (s)", "Inference ms / item", "Item"], body))


def fig_bars(summary: str, metric: str, title: str, xlabel: str, out: str) -> None:
    p = RES / summary
    if not p.exists():
        return
    rows = read_csv(p)
    names = [MODEL_NAMES.get(r["model"], r["model"]) for r in rows]
    m = np.array([float(r[f"{metric}_mean"]) for r in rows])
    s = np.array([float(r[f"{metric}_std"]) for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(rows) + 1.2), dpi=150)
    y = np.arange(len(rows))[::-1]
    ax.barh(y, m, xerr=s, height=0.55, color=SERIES[0], error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 3})
    for yi, mi, si in zip(y, m, s, strict=True):
        ax.text(mi + si + 0.02, yi, f"{mi:.3f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1)
    _style(ax, title, xlabel)
    fig.tight_layout()
    fig.savefig(FIGS / out)
    plt.close(fig)


def fig_confusion() -> None:
    p = RES / "m1_confusion_tiny_context.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    cm = np.array(d["matrix"], dtype=float)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if norm[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(cm)), d["labels"], rotation=30, ha="right")
    ax.set_yticks(range(len(cm)), d["labels"])
    ax.set_xlabel("Predicted", color=TEXT2)
    ax.set_ylabel("Gold", color=TEXT2)
    ax.set_title("M1 tiny (context), CSAbstruct test, seed 0\nconfusion counts; shade = row-normalised",
                 loc="left", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGS / "m1_confusion.png")
    plt.close(fig)


def fig_m4_types() -> None:
    p = RES / "m4_verifier_summary.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    types = ["none", "number", "entity", "negation", "comparative", "unrelated"]
    x = np.arange(len(types))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    for k, r in enumerate(rows):
        m = [float(r.get(f"acc_{t}_mean") or 0) for t in types]
        s = [float(r.get(f"acc_{t}_std") or 0) for t in types]
        ax.bar(x + (k - 1) * w, m, w - 0.03, yerr=s, color=SERIES[k], label=MODEL_NAMES.get(r["model"], r["model"]),
               error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    ax.set_xticks(x, ["supported" if t == "none" else t for t in types])
    ax.set_ylim(0, 1.05)
    _style(ax, "M4 proxy: accuracy by error type (SciTLDR-A test, mean ± std, 3 seeds)", "", "Accuracy")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGS / "m4_per_type.png")
    plt.close(fig)


def fig_curves() -> None:
    panels = [("m1_tiny_context_seed0", "M1 (context)"), ("m2_tiny_seed0", "M2 bi-encoder"),
              ("m4_tiny_seed0", "M4 cross-encoder")]
    panels = [(n, t) for n, t in panels if (RES / "curves" / f"{n}.csv").exists()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.0), dpi=150)
    for ax, (name, title) in zip(np.atleast_1d(axes), panels, strict=True):
        rows = read_csv(RES / "curves" / f"{name}.csv")
        ep = [int(r["epoch"]) for r in rows]
        for k, key in enumerate(("train_loss", "dev_loss")):
            ys = [float(r[key]) for r in rows]
            ax.plot(ep, ys, color=SERIES[k], linewidth=2, marker="o", markersize=4)
            ax.annotate(key.replace("_", " "), (ep[-1], ys[-1]), textcoords="offset points", xytext=(4, 0),
                        fontsize=7, color=TEXT, va="center")
        ax.set_xlim(0.5, ep[-1] + 1.8)
        _style(ax, f"{title}, seed 0", "", "Loss")
        ax.set_xlabel("Epoch", color=TEXT2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(FIGS / "loss_curves.png")
    plt.close(fig)


def fig_lambda() -> None:
    p = RES / "m2_lambda_dev.csv"
    if not p.exists():
        return
    rows = read_csv(p)
    fig, ax = plt.subplots(figsize=(5.2, 3.2), dpi=150)
    seeds = sorted({r["seed"] for r in rows})
    for k, s in enumerate(seeds):
        rs = [r for r in rows if r["seed"] == s]
        lam = [float(r["lambda"]) for r in rs]
        mrr = [float(r["mrr"]) for r in rs]
        ax.plot(lam, mrr, color=SERIES[k % 3], linewidth=2, marker="o", markersize=4, label=f"seed {s}")
    _style(ax, "M2 role-prior weight λ vs dev MRR (SciTLDR-AIC dev)", "", "Dev MRR")
    ax.set_xlabel("λ (0 = no prior)", color=TEXT2)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "m2_lambda_dev.png")
    plt.close(fig)


def inject(path: Path, blocks: dict[str, str]) -> None:
    if not path.exists():
        return
    text = path.read_text()
    for name, content in blocks.items():
        pat = re.compile(rf"(<!-- RESULTS:{name} -->\n).*?(<!-- /RESULTS:{name} -->)", re.S)
        text = pat.sub(lambda m, c=content: m.group(1) + c + m.group(2), text)
    path.write_text(text)


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    blocks = {}
    for name, fn in (("m1", table_m1), ("m2", table_m2), ("m4", table_m4), ("m3", table_m3), ("e2e", table_e2e),
                     ("stats", table_stats), ("data", table_data), ("ablation", table_ablation), ("qasper", table_qasper)):
        md = fn()
        if md:
            (TABLES / f"{name}.md").write_text(md)
            blocks[name] = md
    fig_bars("m1_roles_summary.csv", "macro_f1", "M1 on CSAbstruct test: macro-F1 (mean ± std)", "Macro-F1", "m1_macro_f1.png")
    fig_bars("m2_retrieval_summary.csv", "mrr", "M2 proxy on SciTLDR-AIC test: MRR (mean ± std)", "MRR", "m2_mrr.png")
    fig_bars("m4_verifier_summary.csv", "balanced_accuracy", "M4 proxy on SciTLDR-A test: balanced accuracy",
             "Balanced accuracy", "m4_balanced_accuracy.png")
    fig_confusion()
    fig_m4_types()
    fig_curves()
    fig_lambda()
    inject(ROOT / "README.md", blocks)
    inject(ROOT / "docs" / "REPORT.md", blocks)
    print(f"tables: {sorted(blocks)}; figures: {sorted(p.name for p in FIGS.glob('*.png'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
