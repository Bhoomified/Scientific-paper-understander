"""Data for the model review pages (``GET /review/m1``).

Every number comes from ``results/`` (written by ``experiments/m1_roles.py``), ``configs/``, the CSAbstruct files in
``data/raw/csabstruct/`` or the checkpoint's ``meta.json``. The only typed-in values are the published CSAbstruct
results in :data:`PUBLISHED_M1`, quoted from Table 3 of Cohan et al. (2019) with the page they come from. Anything
that is missing is returned as ``None`` and shown as "Not available".
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from papertrace.common.config import PROJECT_ROOT, load_config, resolve_path
from papertrace.common.io import read_csv, read_json

ROLES = ["background", "objective", "method", "result", "other"]
VARIANTS = {"tiny_context": "with context BiLSTM", "tiny_no_context": "without context BiLSTM"}
MODEL_LABELS = {
    "majority": "Majority class",
    "tfidf_lr": "TF-IDF + logistic regression",
    "tiny_no_context": "Tiny M1 (no context BiLSTM)",
    "tiny_context": "Tiny M1 (with context BiLSTM)",
}
PAPER_URL = "https://arxiv.org/abs/1909.04054"
CODE_URL = "https://github.com/allenai/sequential_sentence_classification"

# Quoted from Cohan et al., "Pretrained Language Models for Sequential Sentence Classification", EMNLP 2019,
# Table 3 ("Abstract sentence classification (micro F1)"), CSAbstruct column, checked against arXiv:1909.04054v2.
# All four rows were run by Cohan et al. on the same CSAbstruct test split; the paper reports the average of 3 seeds
# and uses SciBERT weights for its own model and both BERT baselines.
PUBLISHED_M1 = [
    {"method": "Joint sentence encoding with SciBERT (Cohan et al.)", "model_type": "Pretrained transformer (SciBERT), "
     "all sentences encoded jointly", "score": 83.1},
    {"method": "Hierarchical LSTM + attention + CRF (Jin and Szolovits, 2018)", "model_type": "Hierarchical BiLSTM "
     "with CRF, re-run by Cohan et al. with the authors' code", "score": 81.3},
    {"method": "SciBERT [CLS] + Transformer layer", "model_type": "Pretrained transformer, one sentence at a time, "
     "then a Transformer over sentence vectors", "score": 78.8},
    {"method": "SciBERT [CLS] + Transformer layer + CRF", "model_type": "As above, with a CRF output layer",
     "score": 78.5},
]
PUBLISHED_SOURCE = "Cohan et al., EMNLP 2019, Table 3 (arXiv:1909.04054)"
# Shown to illustrate the comparison rule: a result on a different dataset is listed but marked not comparable.
# Quoted from Lan, Zheng, Ming and Kilicoglu, "Multi-label Sequential Sentence Classification via Large Language
# Model", Findings of EMNLP 2024 (arXiv:2411.15623), Section 5: "CS-ABSTRACT: 0.768" micro-F1.
NOT_COMPARABLE_M1 = [
    {"method": "LLM-SSC (Lan et al., 2024)", "model_type": "Fine-tuned large language model that generates the "
     "label of each sentence", "dataset": "CS-Abstracts (Gonçalves et al., 2020), 654 abstracts",
     "score": 76.8, "source": "Lan et al., Findings of EMNLP 2024, Section 5 (arXiv:2411.15623)",
     "url": "https://arxiv.org/abs/2411.15623", "comparable": False,
     "note": "Different dataset: CS-Abstracts is not CSAbstruct (other abstracts, other label set, no shared test "
             "split)."},
]

# Contributions as listed in Section 1 of the paper (arXiv:1909.04054v2), paraphrased.
CONTRIBUTIONS = [
    "A BERT-based approach to sequential sentence classification that encodes all sentences of a document "
    "together, so each sentence representation can use document-level context without a hierarchical encoder "
    "or a CRF.",
    "CSAbstruct, a new dataset of manually annotated sentences from computer-science abstracts. Unlike structured "
    "biomedical abstracts (PubMed-RCT), CS abstracts are free-form, which makes the task harder.",
    "State-of-the-art results at the time on several datasets for two tasks: abstract sentence classification "
    "(PubMed-RCT, NICTA, CSAbstruct) and extractive summarisation of scientific papers (CSPubSum).",
]
DATASET_FACTS = {
    "name": "CSAbstruct",
    "paper": "Cohan, Beltagy, King, Dalvi and Weld, Pretrained Language Models for Sequential Sentence "
             "Classification, EMNLP 2019",
    "paper_url": PAPER_URL,
    "code_url": CODE_URL,
    "n_abstracts_reported": 2189,
    "labels": [r.upper() for r in ROLES],
    # From Section 3.3 of the paper.
    "construction": "Abstracts from the Semantic Scholar corpus; each sentence labelled by 5 crowd workers on "
                    "Figure-eight, aggregated by agreement weighted with each worker's accuracy on test questions; "
                    "split 75/15/10 into train/dev/test so that the test set has the highest-confidence labels; "
                    "agreement on a random 200-sentence subset was 75%.",
    "licence": "The hosting repository (allenai/sequential_sentence_classification) carries an Apache-2.0 LICENSE "
               "file; its README states no separate licence for the data. Check the original repository before "
               "redistributing.",
}


class Stat(BaseModel):
    mean: float | None = None
    std: float | None = None


class SummaryRow(BaseModel):
    model: str
    label: str
    n_seeds: int | None = None
    metrics: dict[str, Stat]


class RunRow(BaseModel):
    model: str
    seed: int
    metrics: dict[str, float | None]
    epochs: int | None = None


class Confusion(BaseModel):
    variant: str
    labels: list[str]
    matrix: list[list[int]]


class CurvePoint(BaseModel):
    epoch: int
    train_loss: float | None = None
    dev_loss: float | None = None
    dev_macro_f1: float | None = None


class Curve(BaseModel):
    variant: str
    seed: int
    points: list[CurvePoint]


class ModelStat(BaseModel):
    variant: str
    seed: int
    params: int | None = None
    train_time_s: float | None = None
    infer_ms_per_sentence: float | None = None


class SplitStats(BaseModel):
    split: str
    abstracts: int | None = None
    sentences: int | None = None
    sentences_per_abstract: float | None = None
    shares: dict[str, float | None]
    official_abstracts: int | None = None
    official_sentences: int | None = None


class ExampleAbstract(BaseModel):
    abstract_id: str
    split: str
    sentences: list[str]
    labels: list[str]


class Published(BaseModel):
    method: str
    model_type: str
    dataset: str = "CSAbstruct (official test split)"
    metric: str = "micro-F1"
    score: float
    source: str = PUBLISHED_SOURCE
    url: str = PAPER_URL
    comparable: bool = True
    note: str = ""


class ClassGain(BaseModel):
    role: str
    with_context: float | None
    without_context: float | None
    gain: float | None


class Confusable(BaseModel):
    predicted: str
    count: int
    share: float


class Analysis(BaseModel):
    best_model: str | None = None
    macro_gain_from_context: float | None = None
    micro_gain_from_context: float | None = None
    class_gains: list[ClassGain] = Field(default_factory=list)
    hardest_class: str | None = None
    hardest_class_f1: float | None = None
    hardest_class_confusions: list[Confusable] = Field(default_factory=list)
    gap_to_published_micro: float | None = None


class M1Review(BaseModel):
    available: bool
    missing: list[str] = Field(default_factory=list)
    summary: list[SummaryRow] = Field(default_factory=list)
    runs: list[RunRow] = Field(default_factory=list)
    confusion: list[Confusion] = Field(default_factory=list)
    confusion_seed: int | None = None  # confusion matrices and error examples come from this seed's run
    curves: list[Curve] = Field(default_factory=list)
    model_stats: list[ModelStat] = Field(default_factory=list)
    splits: list[SplitStats] = Field(default_factory=list)
    examples: list[ExampleAbstract] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    config_tiny: dict = Field(default_factory=dict)
    config_full: dict = Field(default_factory=dict)
    vocab_size: int | None = None
    checkpoint_available: bool = False
    checkpoint: str = ""
    published: list[Published] = Field(default_factory=list)
    contributions: list[str] = Field(default_factory=list)
    dataset: dict = Field(default_factory=dict)
    analysis: Analysis = Field(default_factory=Analysis)
    full_mode_command: str = ""
    phase2: dict | None = None


def _f(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None  # NaN -> None


def _i(v) -> int | None:
    x = _f(v)
    return int(x) if x is not None else None


METRICS = ["micro_f1", "macro_f1"] + [f"f1_{r}" for r in ROLES]


def _summary(path: Path) -> list[SummaryRow]:
    rows = []
    for r in read_csv(path):
        metrics = {m: Stat(mean=_f(r.get(f"{m}_mean")), std=_f(r.get(f"{m}_std"))) for m in METRICS}
        rows.append(SummaryRow(model=r["model"], label=MODEL_LABELS.get(r["model"], r["model"]),
                               n_seeds=_i(r.get("n_seeds")), metrics=metrics))
    return rows


def _runs(path: Path) -> list[RunRow]:
    return [RunRow(model=r["model"], seed=_i(r["seed"]) or 0, metrics={m: _f(r.get(m)) for m in METRICS + ["dev_macro_f1"]},
                   epochs=_i(r.get("epochs"))) for r in read_csv(path)]


def _splits(stats_path: Path, data_dir: Path) -> list[SplitStats]:
    by_split: dict[str, dict] = {}
    for r in read_csv(stats_path):
        if r["dataset"] != "CSAbstruct":
            continue
        by_split.setdefault(r["split"], {})[r["statistic"]] = r["value"]
    out = []
    for split in ("train", "dev", "test"):
        s = by_split.get(split, {})
        official = _count_official(data_dir / f"{split}.jsonl")
        out.append(SplitStats(
            split=split, abstracts=_i(s.get("abstracts")), sentences=_i(s.get("sentences")),
            sentences_per_abstract=_f(s.get("sentences per abstract")),
            shares={r: _f(s.get(f"share {r}")) for r in ROLES},
            official_abstracts=official[0], official_sentences=official[1]))
    return out


def _count_official(path: Path) -> tuple[int | None, int | None]:
    """Abstract and sentence counts of the downloaded file, before the leakage exclusion."""
    if not path.is_file():
        return None, None
    n_abs = n_sent = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n_abs += 1
                n_sent += len(json.loads(line).get("sentences", []))
    return n_abs, n_sent


def _examples(path: Path, n: int = 3) -> list[ExampleAbstract]:
    """The first ``n`` test abstracts that use at least four different roles (gold labels from the dataset)."""
    if not path.is_file():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            labels = [str(lab).lower() for lab in row.get("labels", [])]
            if len(set(labels)) >= 4 and 4 <= len(labels) <= 8:
                out.append(ExampleAbstract(abstract_id=str(row.get("abstract_id")), split="test",
                                           sentences=list(row["sentences"]), labels=labels))
            if len(out) >= n:
                break
    return out


def _analysis(summary: list[SummaryRow], confusion: list[Confusion], published: list[Published]) -> Analysis:
    by = {s.model: s for s in summary}
    ctx, noctx = by.get("tiny_context"), by.get("tiny_no_context")
    a = Analysis()
    scored = [s for s in summary if s.metrics["macro_f1"].mean is not None]
    if scored:
        a.best_model = max(scored, key=lambda s: s.metrics["macro_f1"].mean).model

    def diff(m: str) -> float | None:
        if ctx is None or noctx is None:
            return None
        x, y = ctx.metrics[m].mean, noctx.metrics[m].mean
        return None if x is None or y is None else x - y

    a.macro_gain_from_context, a.micro_gain_from_context = diff("macro_f1"), diff("micro_f1")
    for r in ROLES:
        a.class_gains.append(ClassGain(role=r, with_context=ctx.metrics[f"f1_{r}"].mean if ctx else None,
                                       without_context=noctx.metrics[f"f1_{r}"].mean if noctx else None,
                                       gain=diff(f"f1_{r}")))
    best = by.get(a.best_model) if a.best_model else None
    if best is not None:
        f1s = {r: best.metrics[f"f1_{r}"].mean for r in ROLES if best.metrics[f"f1_{r}"].mean is not None}
        if f1s:
            a.hardest_class = min(f1s, key=f1s.get)
            a.hardest_class_f1 = f1s[a.hardest_class]
        cm = next((c for c in confusion if c.variant == a.best_model), None)
        if cm is not None and a.hardest_class in cm.labels:
            i = cm.labels.index(a.hardest_class)
            row = cm.matrix[i]
            total = sum(row) or 1
            others = sorted(((cm.labels[j], v) for j, v in enumerate(row) if j != i), key=lambda t: -t[1])
            a.hardest_class_confusions = [Confusable(predicted=lab, count=v, share=v / total)
                                          for lab, v in others if v > 0][:3]
        micro = best.metrics["micro_f1"].mean
        top = max((p.score for p in published if p.comparable), default=None)
        if micro is not None and top is not None:
            a.gap_to_published_micro = top - 100 * micro
    return a


def load_m1_review(results_dir: Path | None = None, configs_dir: Path | None = None, data_dir: Path | None = None,
                   checkpoint: str | Path | None = None) -> M1Review:
    results_dir = results_dir or PROJECT_ROOT / "results"
    configs_dir = configs_dir or PROJECT_ROOT / "configs"
    data_dir = data_dir or PROJECT_ROOT / "data" / "raw" / "csabstruct"
    ckpt = resolve_path(checkpoint or "checkpoints/m1_tiny")
    need = {"summary": results_dir / "m1_roles_summary.csv", "runs": results_dir / "m1_roles_runs.csv"}
    missing = [str(p.relative_to(results_dir.parent)) if p.is_relative_to(results_dir.parent) else str(p)
               for p in need.values() if not p.is_file()]
    review = M1Review(available=not missing, missing=missing, published=[Published(**p) for p in PUBLISHED_M1 + NOT_COMPARABLE_M1],
                      contributions=CONTRIBUTIONS, dataset=DATASET_FACTS, checkpoint=str(ckpt),
                      checkpoint_available=(ckpt / "model.pt").is_file())
    if (configs_dir / "m1_tiny.yaml").is_file():
        review.config_tiny = load_config(configs_dir / "m1_tiny.yaml")
    if (configs_dir / "m1_full.yaml").is_file():
        review.config_full = load_config(configs_dir / "m1_full.yaml")
        review.full_mode_command = ("python -m papertrace.roles.train --config configs/m1_full.yaml --seed 0 "
                                    "--output-dir checkpoints/m1_full_seed0")
    if (ckpt / "meta.json").is_file():
        review.vocab_size = _i(read_json(ckpt / "meta.json").get("vocab_size"))
    if review.vocab_size is None:
        tiny_meta = PROJECT_ROOT / "checkpoints" / "m1_tiny" / "meta.json"
        if tiny_meta.is_file():
            review.vocab_size = _i(read_json(tiny_meta).get("vocab_size"))
    if need["summary"].is_file():
        review.summary = _summary(need["summary"])
    if need["runs"].is_file():
        review.runs = _runs(need["runs"])
        seeds = sorted({r.seed for r in review.runs if r.model.startswith("tiny")})
        review.confusion_seed = seeds[0] if seeds else None
    for variant in VARIANTS:
        p = results_dir / f"m1_confusion_{variant}.json"
        if p.is_file():
            d = read_json(p)
            review.confusion.append(Confusion(variant=variant, labels=d["labels"], matrix=d["matrix"]))
        for seed in range(10):
            c = results_dir / "curves" / f"m1_{variant}_seed{seed}.csv"
            if c.is_file():
                review.curves.append(Curve(variant=variant, seed=seed, points=[
                    CurvePoint(epoch=_i(r["epoch"]) or 0, train_loss=_f(r.get("train_loss")),
                               dev_loss=_f(r.get("dev_loss")), dev_macro_f1=_f(r.get("dev_macro_f1")))
                    for r in read_csv(c)]))
    stats = results_dir / "m1_model_stats.csv"
    if stats.is_file():
        for r in read_csv(stats):
            review.model_stats.append(ModelStat(variant=r["model"].replace("M1 ", ""), seed=_i(r["seed"]) or 0,
                                                params=_i(r.get("params")), train_time_s=_f(r.get("train_time_s")),
                                                infer_ms_per_sentence=_f(r.get("infer_ms_per_item"))))
    if (results_dir / "data_stats.csv").is_file():
        review.splits = _splits(results_dir / "data_stats.csv", data_dir)
    review.examples = _examples(data_dir / "test.jsonl")
    errors = results_dir / "errors" / "m1_errors.jsonl"
    if errors.is_file():
        review.errors = [json.loads(ln) for ln in errors.read_text(encoding="utf-8").splitlines() if ln.strip()]
    phase2_path = results_dir / "phase2" / "m1_summary.json"
    if phase2_path.is_file():
        review.phase2 = read_json(phase2_path)
    review.analysis = _analysis(review.summary, review.confusion, review.published)
    return review
