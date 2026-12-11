import { ArrowRight, ExternalLink } from "lucide-react";
import { RoleTag } from "@/components/RoleTag";
import { ROLE_META } from "@/lib/roles";
import type { M1Review, PublishedResult, ReviewExample, Role } from "@/lib/types";
import { pm, Pill } from "@/components/review/primitives";

export function ExampleAbstract({ ex, index }: { ex: ReviewExample; index: number }) {
  return (
    <figure className="card space-y-2 p-4">
      <figcaption className="flex items-center justify-between text-xs text-muted">
        <span>Example {index + 1} · CSAbstruct {ex.split} split</span><span>gold label from dataset</span>
      </figcaption>
      <ol className="space-y-1.5">
        {ex.sentences.map((s, i) => (
          <li key={i} className="rounded-md py-1 pl-3 pr-2 text-sm leading-relaxed"
            style={{ borderLeft: `4px solid ${ROLE_META[ex.labels[i]].color}`, background: `color-mix(in oklab, ${ROLE_META[ex.labels[i]].color} 9%, transparent)` }}>
            <RoleTag role={ex.labels[i]} className="mr-2 align-middle" />{s}
          </li>
        ))}
      </ol>
    </figure>
  );
}

/** sentence → M1 → role chip, using a real test sentence and its gold label. */
export function PipelineGlyph({ sentence, role }: { sentence: string; role: Role }) {
  return (
    <div className="grid items-center gap-3 md:grid-cols-[minmax(0,1fr)_auto_auto_auto_auto]" aria-label="A sentence goes into M1, which outputs a role">
      <blockquote className="card p-4 text-sm leading-relaxed">“{sentence}”</blockquote>
      <ArrowRight className="mx-auto hidden h-5 w-5 text-muted md:block" aria-hidden />
      <div className="mx-auto rounded-xl bg-accent px-4 py-3 text-center text-sm font-semibold text-accent-fg">M1<br /><span className="text-[11px] font-normal opacity-90">role classifier</span></div>
      <ArrowRight className="mx-auto hidden h-5 w-5 text-muted md:block" aria-hidden />
      <div className="mx-auto space-y-1 text-center">
        <span className="inline-flex rounded-full border px-3 py-1.5" style={{ borderColor: ROLE_META[role].color }}><RoleTag role={role} /></span>
        <p className="text-[11px] text-muted">gold label from dataset</p>
      </div>
    </div>
  );
}

export function OurBaselinesTable({ review }: { review: M1Review }) {
  const best = review.analysis.best_model;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm" data-testid="baselines-table">
        <caption className="pb-2 text-left text-sm font-medium">A. Methods we implemented and ran (CSAbstruct test split, 3 seeds)</caption>
        <thead className="text-xs text-muted">
          <tr className="border-b border-border">
            <th scope="col" className="py-2 pr-4 text-left font-medium">Method</th>
            <th scope="col" className="py-2 pr-4 text-left font-medium">Type</th>
            <th scope="col" className="py-2 pr-4 text-right font-medium">Micro-F1</th>
            <th scope="col" className="py-2 text-right font-medium">Macro-F1</th>
          </tr>
        </thead>
        <tbody>
          {review.summary.map((r) => (
            <tr key={r.model} className="border-b border-border/60">
              <th scope="row" className="py-2 pr-4 text-left font-medium">
                {r.label} {r.model === best && <Pill tone="accent">best of ours</Pill>}
              </th>
              <td className="py-2 pr-4 text-muted">{TYPE[r.model] ?? "—"}</td>
              <td className="py-2 pr-4 text-right tabular-nums">{pm(r.metrics.micro_f1?.mean, r.metrics.micro_f1?.std) ?? "Not available"}</td>
              <td className="py-2 text-right tabular-nums">{pm(r.metrics.macro_f1?.mean, r.metrics.macro_f1?.std) ?? "Not available"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const TYPE: Record<string, string> = {
  majority: "always predicts the most frequent role",
  tfidf_lr: "bag of words, one sentence at a time",
  tiny_no_context: "BiLSTM from scratch, no neighbours",
  tiny_context: "BiLSTM from scratch + context BiLSTM",
};

export function PublishedTable({ rows, ourMicro }: { rows: PublishedResult[]; ourMicro: number | null }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm" data-testid="published-table">
        <caption className="pb-2 text-left text-sm font-medium">B. Published results (as reported by the authors; not re-run by us)</caption>
        <thead className="text-xs text-muted">
          <tr className="border-b border-border">
            {["Method", "Model type", "Dataset", "Metric", "Reported score", "Source"].map((h) => (
              <th key={h} scope="col" className={`py-2 pr-4 font-medium ${h === "Reported score" ? "text-right" : "text-left"}`}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.method}-${r.dataset}`} className={`border-b border-border/60 ${r.comparable ? "" : "text-muted"}`}>
              <th scope="row" className="py-2 pr-4 text-left font-medium">
                {r.method}
                {!r.comparable && <span className="ml-2 align-middle"><Pill tone="warn">not directly comparable</Pill></span>}
                {r.note && <p className="mt-0.5 text-xs font-normal text-muted">{r.note}</p>}
              </th>
              <td className="py-2 pr-4">{r.model_type}</td>
              <td className="py-2 pr-4">{r.dataset}</td>
              <td className="py-2 pr-4">{r.metric}</td>
              <td className="py-2 pr-4 text-right tabular-nums font-medium">{r.score.toFixed(1)}</td>
              <td className="py-2 pr-4"><a href={r.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 underline decoration-border underline-offset-2 hover:text-accent">{r.source}<ExternalLink className="h-3 w-3" aria-hidden /></a></td>
            </tr>
          ))}
          <tr className="bg-accent-soft/40">
            <th scope="row" className="py-2 pr-4 text-left font-medium">Ours: tiny M1 with context <Pill>for reference</Pill></th>
            <td className="py-2 pr-4">BiLSTM, trained from scratch</td>
            <td className="py-2 pr-4">CSAbstruct (official test split)</td>
            <td className="py-2 pr-4">micro-F1</td>
            <td className="py-2 pr-4 text-right tabular-nums font-medium">{ourMicro === null ? "Not available" : (ourMicro * 100).toFixed(1)}</td>
            <td className="py-2 pr-4 text-muted">results/m1_roles_summary.csv</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}
