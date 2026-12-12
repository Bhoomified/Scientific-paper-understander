import type { M1Review, Role } from "@/lib/types";

/** Hand-made test data with distinctive values, so tests can prove the page renders what the API sends. */
const shares = (b: number, o: number, m: number, r: number, x: number): Record<Role, number> => ({ background: b, objective: o, method: m, result: r, other: x });
const stat = (mean: number, std = 0.01) => ({ mean, std, n: 3 });
const metrics = (micro: number, macro: number) => ({
  micro_f1: stat(micro), macro_f1: stat(macro), f1_background: stat(0.8), f1_objective: stat(0.4), f1_method: stat(0.7), f1_result: stat(0.7), f1_other: stat(0.9),
});

export const m1Review: M1Review = {
  available: true, missing: [],
  summary: [
    { model: "majority", label: "Majority class", n_seeds: 3, metrics: metrics(0.3, 0.1) },
    { model: "tfidf_lr", label: "TF-IDF + logistic regression", n_seeds: 3, metrics: metrics(0.6, 0.55) },
    { model: "tiny_no_context", label: "Tiny M1 (no context BiLSTM)", n_seeds: 3, metrics: metrics(0.62, 0.6) },
    { model: "tiny_context", label: "Tiny M1 (with context BiLSTM)", n_seeds: 3, metrics: metrics(0.7123, 0.6987) },
  ],
  runs: [{ model: "tiny_context", seed: 0, metrics: {}, epochs: 5 }],
  confusion: [
    { variant: "tiny_context", labels: ["background", "objective", "method", "result", "other"], matrix: [[40, 5, 3, 2, 0], [4, 10, 6, 0, 0], [2, 3, 30, 5, 0], [0, 0, 4, 20, 1], [0, 0, 0, 1, 9]] },
    { variant: "tiny_no_context", labels: ["background", "objective", "method", "result", "other"], matrix: [[30, 8, 8, 4, 0], [5, 8, 7, 0, 0], [6, 4, 24, 6, 0], [2, 1, 6, 15, 1], [1, 0, 0, 1, 8]] },
  ],
  confusion_seed: 0,
  curves: [{ variant: "tiny_context", seed: 0, points: [{ epoch: 1, train_loss: 1.2, dev_loss: 1.0, dev_macro_f1: 0.5 }, { epoch: 2, train_loss: 0.9, dev_loss: 0.95, dev_macro_f1: 0.6 }] }],
  model_stats: [
    { variant: "tiny_context", seed: 0, params: 2495493, train_time_s: 70, infer_ms_per_sentence: 0.3 },
    { variant: "tiny_no_context", seed: 0, params: 1441541, train_time_s: 60, infer_ms_per_sentence: 0.2 },
  ],
  splits: [
    { split: "train", abstracts: 100, sentences: 700, sentences_per_abstract: 7, shares: shares(0.32, 0.12, 0.32, 0.21, 0.03), official_abstracts: 100, official_sentences: 700 },
    { split: "test", abstracts: 20, sentences: 120, sentences_per_abstract: 6, shares: shares(0.37, 0.11, 0.31, 0.16, 0.05), official_abstracts: 20, official_sentences: 120 },
  ],
  examples: [{ abstract_id: "7", split: "test", sentences: ["Deep nets are popular.", "We aim to make them smaller."], labels: ["background", "objective"] }],
  errors: [],
  config_tiny: { mode: "tiny", model: { use_context: true, embed_dim: 128, encoder_hidden: 128, context_hidden: 256, dropout: 0.1, max_sentence_tokens: 64 }, train: { epochs: 15, batch_size: 16, lr_encoder: 0.002, lr_head: 0.002 } },
  config_full: { mode: "full", model: { pretrained: "allenai/scibert_scivocab_uncased" }, train: { epochs: 8 } },
  vocab_size: 9188,
  checkpoint_available: false, checkpoint: "checkpoints/m1_tiny",
  published: [
    { method: "Published joint model", model_type: "pretrained transformer", dataset: "CSAbstruct", metric: "micro-F1", score: 83.1, source: "Paper A", url: "https://arxiv.org/abs/1909.04054", comparable: true, note: "" },
    { method: "Other-dataset model", model_type: "LLM", dataset: "CS-Abstracts", metric: "micro-F1", score: 76.8, source: "Paper B", url: "https://arxiv.org/abs/2411.15623", comparable: false, note: "Different dataset." },
  ],
  contributions: ["Contribution one.", "Contribution two."],
  dataset: { name: "CSAbstruct", paper: "Cohan et al. 2019", paper_url: "https://arxiv.org/abs/1909.04054", code_url: "https://github.com/allenai/sequential_sentence_classification", n_abstracts_reported: 2189, labels: ["BACKGROUND", "OBJECTIVE", "METHOD", "RESULT", "OTHER"], construction: "Crowd-sourced.", licence: "Check the original repository." },
  analysis: {
    best_model: "tiny_context", macro_gain_from_context: 0.0987, micro_gain_from_context: 0.0923,
    class_gains: [{ role: "background", with_context: 0.8, without_context: 0.7, gain: 0.1 }, { role: "objective", with_context: 0.4, without_context: 0.39, gain: 0.01 }],
    hardest_class: "objective", hardest_class_f1: 0.4,
    hardest_class_confusions: [{ predicted: "method", count: 6, share: 0.3 }],
    gap_to_published_micro: 11.9,
  },
  full_mode_command: "python -m papertrace.roles.train --config configs/m1_full.yaml",
};
