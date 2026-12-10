import type { Choices, ReaderProfile } from "./types";

// Browser storage can be unavailable (private mode, quota, disabled cookies): every access is guarded.
export function load<T>(key: string, fallback: T, valid: (v: unknown) => v is T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw == null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    return valid(parsed) ? parsed : fallback;
  } catch {
    return fallback;
  }
}

export function save(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable: keep the value in memory only */
  }
}

export const PROFILE_KEY = "papertrace.profile";
export const CHOICES_KEY = "papertrace.choices";
export const THEME_KEY = "papertrace.theme";

export const OUR_COURSE: ReaderProfile = {
  level: "undergraduate",
  known_topics: ["python", "cnn", "rnn_lstm", "embeddings", "transformers", "rag", "fine_tuning"],
  free_text: "",
  style: "analogies",
};

export const DEFAULT_CHOICES: Choices = {
  generator: "extractive",
  ollama_model: null,
  retriever: "m2",
  role_prior: true,
  verifier: "m4",
};

export function isProfile(v: unknown): v is ReaderProfile {
  const p = v as ReaderProfile;
  return (
    !!p &&
    ["beginner", "undergraduate", "researcher"].includes(p.level) &&
    Array.isArray(p.known_topics) &&
    typeof p.free_text === "string" &&
    ["analogies", "technical", "visuals"].includes(p.style)
  );
}

export function isChoices(v: unknown): v is Choices {
  const c = v as Choices;
  return (
    !!c &&
    ["extractive", "ollama", "fine_tuned"].includes(c.generator) &&
    ["m2", "bm25"].includes(c.retriever) &&
    typeof c.role_prior === "boolean" &&
    ["m4", "lexical", "off"].includes(c.verifier)
  );
}
