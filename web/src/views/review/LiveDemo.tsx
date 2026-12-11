import { AlertTriangle, Loader2, Play } from "lucide-react";
import { useState } from "react";
import { RoleTag } from "@/components/RoleTag";
import { Button } from "@/components/ui/button";
import { api, ApiError } from "@/lib/api";
import { ROLE_META, ROLES } from "@/lib/roles";
import type { ReviewExample, RolePredictResponse } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Paste text or pick a real test abstract; the trained checkpoint labels each sentence. Nothing is faked. */
export function LiveDemo({ examples, checkpointAvailable }: { examples: ReviewExample[]; checkpointAvailable: boolean }) {
  const [text, setText] = useState(examples[0]?.sentences.join(" ") ?? "");
  const [picked, setPicked] = useState<ReviewExample | null>(examples[0] ?? null);
  const [res, setRes] = useState<RolePredictResponse | null>(null);
  const [err, setErr] = useState<{ status: number; message: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const run = async () => {
    setBusy(true); setErr(null); setRes(null);
    try {
      const sameAsExample = picked && text === picked.sentences.join(" ");
      setRes(await api.predictRoles(sameAsExample ? { sentences: picked.sentences } : { text }));
    } catch (e) {
      setErr({ status: e instanceof ApiError ? e.status : 0, message: e instanceof Error ? e.message : String(e) });
    } finally { setBusy(false); }
  };
  const gold = picked && res && text === picked.sentences.join(" ") ? picked.labels : null;
  const missing = err?.status === 503 || (!checkpointAvailable && !res);

  return (
    <div className="card space-y-4 p-5" data-testid="live-demo">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-semibold">Try the trained M1 model</h4>
        <span className="rounded-full border border-accent/40 bg-accent-soft px-2 py-0.5 text-[11px] font-medium">live prediction</span>
      </div>
      {examples.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 text-sm">
          <span className="text-muted">Real test abstracts:</span>
          {examples.map((ex, i) => (
            <button key={ex.abstract_id} type="button" aria-pressed={picked?.abstract_id === ex.abstract_id}
              onClick={() => { setPicked(ex); setText(ex.sentences.join(" ")); setRes(null); }}
              className={cn("rounded-lg border px-2.5 py-1 text-xs", picked?.abstract_id === ex.abstract_id ? "border-accent bg-accent-soft" : "border-border hover:bg-surface-2")}>
              Example {i + 1}
            </button>
          ))}
        </div>
      )}
      <label className="block space-y-1.5">
        <span className="text-sm font-medium">Sentences to label</span>
        <textarea value={text} onChange={(e) => setText(e.target.value)} rows={4} maxLength={8000}
          className="w-full rounded-lg border border-border bg-surface px-3 py-2 text-sm leading-relaxed focus-visible:outline-2 focus-visible:outline-accent" />
      </label>
      <div className="flex items-center gap-3">
        <Button variant="primary" onClick={run} disabled={busy || !text.trim()}>
          {busy ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <Play className="h-4 w-4" aria-hidden />}Label sentences
        </Button>
        <span className="text-xs text-muted">Sentences are split with the pipeline's own splitter (max 40).</span>
      </div>
      {missing && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-warn/50 p-3 text-sm">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warn" aria-hidden />
          <div>
            <p className="font-medium">Model not loaded: run <code className="rounded bg-surface-2 px-1">make train-tiny</code></p>
            {err?.message && <p className="mt-1 text-xs text-muted">{err.message}</p>}
          </div>
        </div>
      )}
      {err && err.status !== 503 && <p role="alert" className="text-sm text-warn">Request failed ({err.status || "network"}): {err.message}</p>}
      {res && (
        <ol className="space-y-3" aria-label="Predicted roles">
          {res.predictions.map((p, i) => {
            const conf = p.probs[p.label];
            const right = gold ? gold[i] === p.label : null;
            return (
              <li key={i} className="rounded-lg border border-border p-3" style={{ borderLeft: `4px solid ${ROLE_META[p.label].color}` }}>
                <div className="flex flex-wrap items-center gap-2">
                  <RoleTag role={p.label} />
                  <span className="text-xs tabular-nums text-muted">{(conf * 100).toFixed(1)}% confidence</span>
                  {gold && (
                    <span className={cn("text-xs", right ? "text-good" : "text-warn")}>
                      {right ? "✓ matches" : "✗ differs from"} gold label from dataset ({ROLE_META[gold[i]].label})
                    </span>
                  )}
                </div>
                <p className="mt-1.5 text-sm leading-relaxed">{p.sentence}</p>
                <div className="mt-2 grid grid-cols-5 gap-2" aria-label="Probability per role">
                  {ROLES.map((r) => (
                    <div key={r} className="space-y-0.5" title={`${ROLE_META[r].label}: ${(p.probs[r] * 100).toFixed(1)}%`}>
                      <div className="h-1.5 overflow-hidden rounded-full bg-surface-2">
                        <div className="h-full rounded-full" style={{ width: `${p.probs[r] * 100}%`, background: ROLE_META[r].color }} />
                      </div>
                      <p className="truncate text-[10px] text-muted">{ROLE_META[r].label} {(p.probs[r] * 100).toFixed(0)}%</p>
                    </div>
                  ))}
                </div>
              </li>
            );
          })}
        </ol>
      )}
      {res && <p className="text-xs text-muted">{res.note} ({res.checkpoint}).</p>}
    </div>
  );
}
