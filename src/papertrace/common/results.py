"""Display names and evaluation-card definitions for results produced under ``results/``.

Used by ``scripts/make_figures.py`` (tables and figures) and by the API's ``GET /results`` (dashboard), so both
show the same names. No number is defined here: every value is read from ``results/*.csv``.
"""

from __future__ import annotations

MODEL_NAMES = {
    "majority": "Majority class", "tfidf_lr": "TF-IDF + LR", "tiny_no_context": "Tiny M1 (no context BiLSTM)",
    "tiny_context": "Tiny M1 (with context BiLSTM)", "bm25": "BM25", "dense": "Tiny M2 bi-encoder",
    "dense+role_prior": "Tiny M2 + role prior (M1)", "tfidf": "TF-IDF cosine",
    "untuned_encoder": "Untuned tiny encoder", "tiny_biencoder": "Tiny M2 bi-encoder",
    "tiny_biencoder+role_prior": "Tiny M2 + role prior (M1)", "lexical_overlap": "Lexical overlap",
    "tfidf_pair_lr": "TF-IDF pair features + LR", "tiny_cross_encoder": "Tiny M4 cross-encoder",
    "lead_1": "Lead-1 sentence", "extractive_m2": "Extractive via M2",
}

# Dashboard cards: results table (results/tables/<table>.md) + chart series (results/<csv>).
EVAL_CARDS = [
    {"key": "m1", "title": "M1 · Rhetorical roles (CSAbstruct test)", "table": "m1", "csv": "m1_roles_summary.csv",
     "metrics": [("macro_f1", "Macro-F1"), ("micro_f1", "Micro-F1")]},
    {"key": "m2", "title": "M2 · Evidence retrieval (SciTLDR proxy)", "table": "m2", "csv": "m2_retrieval_summary.csv",
     "metrics": [("mrr", "MRR"), ("recall@1", "Recall@1"), ("recall@5", "Recall@5")]},
    {"key": "m3", "title": "M3 · TLDR baselines (SciTLDR test)", "table": "m3", "csv": "m3_baselines_rouge.csv",
     "metrics": [("rouge1_max", "ROUGE-1 (max)"), ("rouge2_max", "ROUGE-2 (max)"), ("rougeL_max", "ROUGE-L (max)")]},
    {"key": "m4", "title": "M4 · Claim verification (SciTLDR synthetic errors)", "table": "m4",
     "csv": "m4_verifier_summary.csv",
     "metrics": [("balanced_accuracy", "Balanced acc."), ("f1", "F1"), ("auroc", "AUROC")]},
]
EXTRA_TABLES = ["qasper", "e2e", "ablation", "stats", "data"]
