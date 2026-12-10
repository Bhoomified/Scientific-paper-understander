import { Lightbulb } from "lucide-react";
import type { DeepResult } from "@/lib/types";
import { ClaimItem } from "./ClaimItem";
import { TeachingAid } from "./SummaryView";

export function DeepView({ d }: { d: DeepResult }) {
  return (
    <div className="space-y-6">
      {d.sections.map((s, n) => (
        <section key={s.key} className="card p-5" aria-labelledby={`sec-${s.key}`}>
          <h2 id={`sec-${s.key}`} className="mb-2 flex items-baseline gap-3 text-base font-semibold">
            <span className="text-xs font-medium text-muted tabular-nums">{String(n + 1).padStart(2, "0")}</span>{s.title}
          </h2>
          <ul className="-mx-3">{s.plain_explanation.map((c, i) => (
            <ClaimItem key={i} claim={c} className={s.analogy?.maps_to_claim === i ? "ring-1 ring-accent/30" : ""} />
          ))}</ul>
          <div className="mt-3 space-y-3">
            {s.analogy && (
              <TeachingAid label="Analogy">
                <span className="flex gap-2"><Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-accent" aria-hidden />
                  <span>{s.analogy.text} <span className="text-muted">(explains: “{s.analogy.maps_to}”, the highlighted claim above)</span></span></span>
              </TeachingAid>
            )}
            {s.why_it_matters && <p className="text-sm text-muted"><b className="text-fg">Why it matters</b> (teaching aid): {s.why_it_matters}</p>}
          </div>
        </section>
      ))}
      {d.glossary.length > 0 && (
        <section className="card p-5" aria-labelledby="glossary">
          <h2 id="glossary" className="mb-2 text-base font-semibold">Glossary</h2>
          <dl className="space-y-1">
            {d.glossary.map((g) => (
              <div key={g.term} className="-mx-3">
                <dt className="px-3 pt-2 text-sm font-semibold">{g.term}</dt>
                <dd><ClaimItem as="div" claim={g.definition} className="pt-1" /></dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </div>
  );
}
