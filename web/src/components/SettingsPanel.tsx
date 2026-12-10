import type { Choices, ComponentOption, ComponentsInfo } from "@/lib/types";
import { Select, type SelectOption } from "./ui/select";
import { Switch } from "./ui/switch";
import { Tooltip } from "./ui/tooltip";

const opt = (o: ComponentOption): SelectOption => ({ value: o.value, label: o.label, help: o.help, disabled: !o.available, reason: o.reason });

function Field({ id, label, help, children }: { id: string; label: string; help: string; children: React.ReactNode }) {
  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="text-sm font-medium">{label}</label>
      {children}
      <p className="text-xs text-muted">{help}</p>
    </div>
  );
}

/** Grouped dropdowns for every model choice. Unavailable options stay visible, greyed out, with the reason. */
export function SettingsPanel({ info, choices, onChange, onPreset, idPrefix = "s" }: {
  info: ComponentsInfo; choices: Choices; onChange: (c: Choices) => void; onPreset?: (key: string) => void; idPrefix?: string;
}) {
  const set = (patch: Partial<Choices>) => onChange({ ...choices, ...patch });
  const ollamaOptions: SelectOption[] = info.ollama.models.map((m) => ({ value: m, label: m }));
  const id = (s: string) => `${idPrefix}-${s}`;
  return (
    <div className="space-y-6">
      {onPreset && (
        <Field id={id("preset")} label="Presets" help="Start from a sensible combination, then adjust below.">
          <Select id={id("preset")} label="Presets" value="" onChange={onPreset}
            options={info.presets.map((p) => ({ value: p.key, label: p.label, help: p.help }))} />
        </Field>
      )}
      <fieldset className="space-y-4 rounded-xl border border-border p-4">
        <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-muted">Generator (M3)</legend>
        <Field id={id("generator")} label="Generator" help="Writes every sentence you read. Deep and visual levels need an LLM.">
          <Select id={id("generator")} label="Generator" value={choices.generator}
            onChange={(v) => set({ generator: v as Choices["generator"], ollama_model: v === "ollama" ? choices.ollama_model ?? info.ollama.models[0] ?? null : choices.ollama_model })}
            options={info.generators.map(opt)} />
        </Field>
        {choices.generator === "ollama" && (
          <Field id={id("ollama")} label="Ollama model" help={`Listed live from ${info.ollama.url}.`}>
            <Select id={id("ollama")} label="Ollama model" value={choices.ollama_model ?? ""} onChange={(v) => set({ ollama_model: v })}
              options={ollamaOptions.length ? ollamaOptions : [{ value: "", label: "No models found", disabled: true, reason: info.ollama.reason }]} />
          </Field>
        )}
      </fieldset>
      <fieldset className="space-y-4 rounded-xl border border-border p-4">
        <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-muted">Evidence (M1 + M2)</legend>
        <Field id={id("retriever")} label="Retriever" help="Finds the paragraphs the generator may use.">
          <Select id={id("retriever")} label="Retriever" value={choices.retriever} onChange={(v) => set({ retriever: v as Choices["retriever"] })}
            options={info.retrievers.map(opt)} />
        </Field>
        <div className="flex items-start justify-between gap-4">
          <div>
            <label htmlFor={id("prior")} className="text-sm font-medium">Role prior</label>
            <p className="text-xs text-muted">{info.role_prior.available ? info.role_prior.help : `Unavailable: ${info.role_prior.reason}`}</p>
          </div>
          <Tooltip content={info.role_prior.available ? "" : info.role_prior.reason}>
            <span><Switch id={id("prior")} label="Role prior" checked={choices.role_prior && info.role_prior.available}
              disabled={!info.role_prior.available || choices.retriever !== "m2"} onChange={(v) => set({ role_prior: v })} /></span>
          </Tooltip>
        </div>
      </fieldset>
      <fieldset className="space-y-4 rounded-xl border border-border p-4">
        <legend className="px-1 text-xs font-semibold uppercase tracking-wide text-muted">Verification (M4)</legend>
        <Field id={id("verifier")} label="Verifier" help="Checks every factual claim against its cited paragraphs.">
          <Select id={id("verifier")} label="Verifier" value={choices.verifier} onChange={(v) => set({ verifier: v as Choices["verifier"] })}
            options={info.verifiers.map(opt)} />
        </Field>
      </fieldset>
    </div>
  );
}

/** Replace choices the server cannot run (e.g. a stored M4 choice after checkpoints were deleted). */
export function sanitizeChoices(c: Choices, info: ComponentsInfo): Choices {
  const ok = (list: ComponentOption[], v: string) => list.some((o) => o.value === v && o.available);
  const best = info.presets.find((p) => p.key === "best")?.choices;
  return {
    generator: ok(info.generators, c.generator) ? c.generator : best?.generator ?? "extractive",
    ollama_model: c.ollama_model && info.ollama.models.includes(c.ollama_model) ? c.ollama_model : best?.ollama_model ?? null,
    retriever: ok(info.retrievers, c.retriever) ? c.retriever : "bm25",
    role_prior: c.role_prior && info.role_prior.available,
    verifier: ok(info.verifiers, c.verifier) ? c.verifier : "lexical",
  };
}
