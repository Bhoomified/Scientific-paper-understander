// Mirrors the pydantic models in src/papertrace/common/schema.py and src/papertrace/api/main.py.
export type Role = "background" | "objective" | "method" | "result" | "other";
export type Level = "summary" | "deep" | "visual";
export type ClaimStatus = "supported" | "rewritten" | "withheld" | "unverified" | "error";

export interface Paragraph {
  id: string;
  section: string;
  page: number;
  text: string;
  role_probs: Record<Role, number> | null;
  boxes: number[][]; // [page, x0, y0, x1, y1] normalised to the page
}

export interface Claim {
  text: string;
  cites: string[];
  verified: boolean;
  score: number | null;
  status: ClaimStatus;
  original_text: string | null;
  field: string | null;
}

export interface KeyNumber { value: string; claim: Claim }
export interface SummaryResult { tldr: Claim | null; key_points: Claim[]; key_numbers: KeyNumber[]; audience: string }
export interface Analogy { text: string; maps_to: string; maps_to_claim: number }
export interface DeepSection {
  key: string;
  title: string;
  plain_explanation: Claim[];
  analogy: Analogy | null;
  why_it_matters: string;
}
export interface GlossaryTerm { term: string; definition: Claim }
export interface DeepResult { sections: DeepSection[]; glossary: GlossaryTerm[] }
export interface MethodStep { id: string; label: string; detail: Claim; next: string[] }
export interface ResultPoint {
  metric: string;
  method: string;
  dataset: string;
  value: string;
  numeric: number;
  cites: string[];
  is_proposed: boolean;
}
export interface ConceptNode { id: string; label: string }
export interface ConceptEdge { source: string; target: string; relation: "uses" | "improves" | "compares_with"; claim: Claim }
export interface VisualResult {
  method_flow: MethodStep[];
  results_chart: ResultPoint[];
  concept_nodes: ConceptNode[];
  concept_edges: ConceptEdge[];
}
export interface TrustCounts { verified: number; rewritten: number; withheld: number; unverified: number }

export interface LevelResult {
  level: Level;
  summary: SummaryResult | null;
  deep: DeepResult | null;
  visual: VisualResult | null;
  withheld: Claim[];
  trust: TrustCounts;
  meta: {
    components?: { roles: string; retriever: string; generator: string; generator_backend: string; verifier: string };
    notes?: string[];
    error?: string;
    cached?: boolean;
    latency_ms?: Record<string, number>;
    [key: string]: unknown;
  };
}

export interface Paper {
  paper_id: string;
  filename: string;
  title: string;
  authors: string;
  source: string;
  has_pdf: boolean;
  n_paragraphs: number;
  paragraphs: Paragraph[];
  notes: string[];
}

export interface MapBlock { id: string; section: string; page: number; role: Role | null; n_words: number }
export interface PaperMap { blocks: MapBlock[]; role_counts: Record<Role, number> }

export type GeneratorChoice = "extractive" | "ollama" | "fine_tuned";
export interface Choices {
  generator: GeneratorChoice;
  ollama_model: string | null;
  retriever: "m2" | "bm25";
  role_prior: boolean;
  verifier: "m4" | "lexical" | "off";
}

export interface ComponentOption { value: string; label: string; help: string; available: boolean; reason: string }
export interface Preset { key: string; label: string; help: string; choices: Choices; compare_with?: Choices }
export interface SetupStep { item: string; why: string; commands: string[] }
export interface ComponentsInfo {
  generators: ComponentOption[];
  retrievers: ComponentOption[];
  verifiers: ComponentOption[];
  role_prior: ComponentOption;
  ollama: { url: string; reachable: boolean; models: string[]; reason: string };
  presets: Preset[];
  setup: SetupStep[];
  setup_required: boolean;
}

export type ReaderLevel = "beginner" | "undergraduate" | "researcher";
export type Style = "analogies" | "technical" | "visuals";
export interface ReaderProfile { level: ReaderLevel; known_topics: string[]; free_text: string; style: Style }

export interface Sample {
  id: string;
  arxiv_id: string;
  title: string;
  authors: string;
  venue: string;
  license: string;
  available: boolean;
}

export interface Answer {
  question: string;
  answer: string;
  cites: string[];
  verified: boolean | null;
  score: number | null;
  status: ClaimStatus;
}

export interface ResultTable { caption: string; columns: string[]; rows: string[][]; notes: string[] }
export interface ResultCard {
  key: string;
  title: string;
  table: ResultTable;
  metrics: { key: string; label: string }[];
  series: { model: string; label: string; values: Record<string, { mean: number; std: number }> }[];
}
export interface ResultsPayload {
  cards: ResultCard[];
  extra_tables: { key: string; table: ResultTable }[];
  figures: string[];
  run_info: { seeds?: number[]; subset?: number | null };
  label: string;
}

export type StageStatus = "pending" | "running" | "done" | "error";
export interface StageEvent { stage: string; status: StageStatus; detail: string }

// ---- Model review pages (GET /review/m1, POST /roles/predict)
export type Stat = { mean: number | null; std: number | null };
export type ReviewSummaryRow = { model: string; label: string; n_seeds: number | null; metrics: Record<string, Stat> };
export type ReviewRun = { model: string; seed: number; metrics: Record<string, number | null>; epochs: number | null };
export type ReviewConfusion = { variant: string; labels: Role[]; matrix: number[][] };
export type CurvePoint = { epoch: number; train_loss: number | null; dev_loss: number | null; dev_macro_f1: number | null };
export type ReviewCurve = { variant: string; seed: number; points: CurvePoint[] };
export type ReviewModelStat = { variant: string; seed: number; params: number | null; train_time_s: number | null; infer_ms_per_sentence: number | null };
export type ReviewSplit = {
  split: string; abstracts: number | null; sentences: number | null; sentences_per_abstract: number | null;
  shares: Record<Role, number | null>; official_abstracts: number | null; official_sentences: number | null;
};
export type ReviewExample = { abstract_id: string; split: string; sentences: string[]; labels: Role[] };
export type ReviewError = { abstract_id: string; position: number; n_sentences: number; sentence: string; gold: Role; pred: Role; confidence: number; prev?: string };
export type PublishedResult = {
  method: string; model_type: string; dataset: string; metric: string; score: number; source: string; url: string;
  comparable: boolean; note: string;
};
export type ReviewAnalysis = {
  best_model: string | null; macro_gain_from_context: number | null; micro_gain_from_context: number | null;
  class_gains: { role: Role; with_context: number | null; without_context: number | null; gain: number | null }[];
  hardest_class: Role | null; hardest_class_f1: number | null;
  hardest_class_confusions: { predicted: Role; count: number; share: number }[];
  gap_to_published_micro: number | null;
};
export type M1Config = {
  mode?: string;
  model?: Record<string, number | boolean | string>;
  train?: Record<string, number | string>;
  data?: Record<string, string>;
  [key: string]: unknown;
};
export type Phase2Run = { seed: number; variant: string; macro_f1: number; micro_f1: number; dev_macro_f1: number; params: number; train_time_s: number; device: string; per_class: Record<string, { f1: number; precision: number; recall: number; support: number }>; confusion_matrix: number[][]; labels: string[] };
export type M1Review = {
  phase2?: { selected: Phase2Run; runs: Phase2Run[]; macro_mean: number; macro_std: number | null; micro_mean: number; ablation_runs: Phase2Run[] } | null;
  available: boolean; missing: string[];
  summary: ReviewSummaryRow[]; runs: ReviewRun[]; confusion: ReviewConfusion[]; confusion_seed: number | null;
  curves: ReviewCurve[]; model_stats: ReviewModelStat[]; splits: ReviewSplit[]; examples: ReviewExample[];
  errors: ReviewError[]; config_tiny: M1Config; config_full: M1Config; vocab_size: number | null;
  checkpoint_available: boolean; checkpoint: string; published: PublishedResult[]; contributions: string[];
  dataset: { name: string; paper: string; paper_url: string; code_url: string; n_abstracts_reported: number; labels: string[]; construction: string; licence: string };
  analysis: ReviewAnalysis; full_mode_command: string;
};
export type RolePrediction = { sentence: string; label: Role; probs: Record<Role, number> };
export type RolePredictResponse = { labels: Role[]; predictions: RolePrediction[]; checkpoint: string; note: string };
