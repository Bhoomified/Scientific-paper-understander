import type { Claim, ComponentsInfo, Paper } from "@/lib/types";

export const claim = (over: Partial<Claim> = {}): Claim => ({
  text: "TraceNet encodes each paragraph with a bidirectional LSTM.", cites: ["P2"], verified: true, score: 0.91,
  status: "supported", original_text: null, field: "method", ...over,
});

export const paper: Paper = {
  paper_id: "abc123", filename: "paper.pdf", title: "TraceNet", authors: "A. Author", source: "upload", has_pdf: true,
  n_paragraphs: 3, notes: [],
  paragraphs: [
    { id: "P1", section: "Abstract", page: 1, text: "We study claim verification.", role_probs: { background: 0.1, objective: 0.8, method: 0.05, result: 0.03, other: 0.02 }, boxes: [[1, 0.1, 0.1, 0.9, 0.2]] },
    { id: "P2", section: "Method", page: 1, text: "TraceNet encodes each paragraph with a bidirectional LSTM.", role_probs: { background: 0.05, objective: 0.05, method: 0.85, result: 0.03, other: 0.02 }, boxes: [[1, 0.1, 0.4, 0.9, 0.5], [2, 0.1, 0.1, 0.9, 0.15]] },
    { id: "P3", section: "Results", page: 2, text: "Recall@10 improves from 61.2 to 68.4.", role_probs: null, boxes: [] },
  ],
};

const option = (value: string, label: string, available = true, reason = "") => ({ value, label, help: `${label} help`, available, reason });

export const info: ComponentsInfo = {
  generators: [option("extractive", "Extractive baseline"), option("ollama", "Ollama model (zero-shot)", false, "Ollama is not running"),
    option("fine_tuned", "Fine-tuned Qwen3-4B (LoRA)", false, "adapter missing")],
  retrievers: [option("m2", "M2 dense retriever", false, "checkpoint missing: run `make train-tiny`"), option("bm25", "BM25")],
  verifiers: [option("m4", "M4 verifier"), option("lexical", "Lexical baseline"), option("off", "Off")],
  role_prior: option("on", "Role prior", false, "needs M1"),
  ollama: { url: "http://localhost:11434", reachable: false, models: [], reason: "Ollama is not running" },
  presets: [{ key: "best", label: "Best available", help: "", choices: { generator: "extractive", ollama_model: null, retriever: "bm25", role_prior: false, verifier: "m4" } }],
  setup: [], setup_required: true,
};
