import type {
  Answer,
  Choices,
  ComponentsInfo,
  Level,
  LevelResult,
  Paper,
  PaperMap,
  ReaderProfile,
  M1Review,
  ResultsPayload,
  RolePredictResponse,
  Sample,
  StageEvent,
} from "./types";

export const API = "/api";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  components: () => request<ComponentsInfo>("/components"),
  samples: () => request<{ samples: Sample[]; download_command: string }>("/samples"),
  loadSample: (id: string) => request<Paper>(`/samples/${encodeURIComponent(id)}`, { method: "POST" }),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Paper>("/papers", { method: "POST", body: form });
  },
  arxiv: (arxivId: string) => request<Paper>("/papers/arxiv", json({ arxiv_id: arxivId })),
  paper: (id: string) => request<Paper>(`/papers/${id}`),
  map: (id: string) => request<PaperMap>(`/papers/${id}/map`),
  pdfUrl: (id: string) => `${API}/papers/${id}/pdf`,
  results: () => request<ResultsPayload>("/results"),
  reviewM1: () => request<M1Review>("/review/m1"),
  predictRoles: (input: { sentences: string[] } | { text: string }) => request<RolePredictResponse>("/roles/predict", json(input)),
  figureUrl: (name: string) => `${API}/results/figures/${encodeURIComponent(name)}`,
  ask: (paperId: string, question: string, choices: Choices) =>
    request<Answer>("/ask", json({ paper_id: paperId, question, ...choicesBody(choices) })),
};

export function choicesBody(c: Choices) {
  return {
    generator: c.generator,
    ollama_model: c.generator === "ollama" ? c.ollama_model : null,
    retriever: c.retriever,
    role_prior: c.role_prior,
    verifier: c.verifier,
  };
}

/** Split a text/event-stream body into (event, data) pairs; returns the unparsed remainder. */
export function parseSse(buffer: string): { events: { event: string; data: unknown }[]; rest: string } {
  const events: { event: string; data: unknown }[] = [];
  const blocks = buffer.split("\n\n");
  const rest = blocks.pop() ?? "";
  for (const block of blocks) {
    let event = "message";
    const data: string[] = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (data.length) events.push({ event, data: JSON.parse(data.join("\n")) });
  }
  return { events, rest };
}

/** POST /explain?stream=true: reports pipeline stages as they happen and resolves with the level result. */
export async function streamExplain(
  args: { paperId: string; level: Level; profile: ReaderProfile; choices: Choices; refresh?: boolean },
  onStage: (e: StageEvent) => void,
  signal?: AbortSignal,
): Promise<LevelResult> {
  const res = await fetch(`${API}/explain?stream=true`, {
    ...json({
      paper_id: args.paperId,
      level: args.level,
      profile: args.profile,
      components: choicesBody(args.choices),
      refresh: Boolean(args.refresh),
    }),
    signal,
  });
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, String(detail));
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parsed = parseSse(buffer);
    buffer = parsed.rest;
    for (const { event, data } of parsed.events) {
      if (event === "stage") onStage(data as StageEvent);
      else if (event === "result") return data as LevelResult;
      else if (event === "error") {
        const err = data as { status: number; detail: string };
        throw new ApiError(err.status, err.detail);
      }
    }
  }
  throw new ApiError(500, "the explanation stream ended without a result");
}
