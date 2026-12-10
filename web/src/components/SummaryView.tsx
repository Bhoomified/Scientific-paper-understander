import { Users } from "lucide-react";
import type { SummaryResult } from "@/lib/types";
import { Cites } from "./CitationChip";
import { ClaimItem } from "./ClaimItem";
import { StatusBadge } from "./StatusBadge";

export function TeachingAid({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <aside className="rounded-xl border border-dashed border-accent/50 bg-accent-soft/50 p-4 text-sm leading-relaxed">
      <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-accent">{label} · teaching aid, not from the paper</p>
      {children}
    </aside>
  );
}

export function SummaryView({ s }: { s: SummaryResult }) {
  return (
    <div className="space-y-6">
      {s.tldr && (
        <section className="card p-5" aria-labelledby="tldr">
          <h2 id="tldr" className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted">TLDR</h2>
          <ClaimItem as="div" claim={s.tldr} className="p-0 text-lg hover:bg-transparent" />
        </section>
      )}
      {s.key_numbers.length > 0 && (
        <section aria-labelledby="numbers">
          <h2 id="numbers" className="mb-3 text-sm font-semibold">Key numbers</h2>
          <div className="grid gap-3 [grid-template-columns:repeat(auto-fill,minmax(14rem,1fr))]">
            {s.key_numbers.map((n, i) => (
              <div key={i} className="card flex flex-col gap-2 p-4">
                <span className="text-2xl font-semibold tabular-nums tracking-tight">{n.value}</span>
                <p className="line-clamp-3 text-sm text-muted" title={n.claim.text}>{n.claim.text}</p>
                <div className="mt-auto flex flex-wrap items-center gap-2"><StatusBadge claim={n.claim} /><Cites ids={n.claim.cites} /></div>
              </div>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">Each number occurs word for word in the paragraph it cites (checked in code).</p>
        </section>
      )}
      <section className="card p-2" aria-labelledby="points">
        <h2 id="points" className="px-3 pt-3 text-sm font-semibold">Key points</h2>
        {s.key_points.length ? <ul>{s.key_points.map((c, i) => <ClaimItem key={i} claim={c} />)}</ul>
          : <p className="p-3 text-sm text-muted">No key point passed verification.</p>}
      </section>
      {s.audience ? (
        <TeachingAid label="Who should read this"><span className="flex gap-2"><Users className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden />{s.audience}</span></TeachingAid>
      ) : (
        <p className="text-xs text-muted">"Who should read this" is written by a language model; the extractive baseline leaves it out.</p>
      )}
    </div>
  );
}
