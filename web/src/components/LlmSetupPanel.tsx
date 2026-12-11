import { Cpu, Terminal } from "lucide-react";
import type { ComponentsInfo, Level } from "@/lib/types";
import { Button } from "./ui/button";

/** Shown instead of fake text when the active generator cannot write a level. */
export function LlmSetupPanel({ level, info, onOpenSettings }: { level: Level; info: ComponentsInfo | null; onOpenSettings: () => void }) {
  const what = level === "deep" ? "Deep explanations and analogies" : "Method flows, results charts and concept maps";
  const ollama = info?.ollama;
  return (
    <section className="card space-y-4 p-6" aria-labelledby="llm-setup-title">
      <div className="flex items-center gap-3">
        <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-soft text-accent"><Cpu className="h-5 w-5" aria-hidden /></span>
        <div>
          <h2 id="llm-setup-title" className="font-semibold">{what} need a language model</h2>
          <p className="text-sm text-muted">The extractive baseline can only copy sentences, so it writes the quick summary only. PaperTrace never fills this view with made-up text.</p>
        </div>
      </div>
      <ol className="space-y-3 text-sm">
        <li><b>1. Install Ollama</b> (macOS: <code className="rounded bg-surface-2 px-1">brew install ollama</code>, or the installer from ollama.com) and start it: <code className="rounded bg-surface-2 px-1">ollama serve</code></li>
        <li><b>2. Download the model</b> (about 2.5 GB):
          <pre className="mt-2 flex items-center gap-2 rounded-lg bg-surface-2 px-3 py-2 font-mono text-xs"><Terminal className="h-3.5 w-3.5 text-muted" aria-hidden />ollama pull qwen3:4b</pre>
        </li>
        <li><b>3. Choose it</b> under Settings → Generator → Ollama model. The list is read live from {ollama?.url ?? "http://localhost:11434"}.</li>
      </ol>
      {ollama && <p className="text-xs text-muted">Status: {ollama.reachable ? `Ollama is running with ${ollama.models.length} model(s)` : ollama.reason}.</p>}
      <Button variant="primary" onClick={onOpenSettings}>Open settings</Button>
    </section>
  );
}
