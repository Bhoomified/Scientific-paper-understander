import { ArrowLeft, FlaskConical } from "lucide-react";
import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ErrorBar, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ThemeToggle } from "@/components/ThemeToggle";
import { ModelReviewsMenu } from "@/components/review/ModelReviewsMenu";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { navigate } from "@/lib/router";
import type { ResultCard, ResultsPayload, ResultTable } from "@/lib/types";

const SERIES = [1, 2, 3, 4, 5].map((i) => `var(--color-series-${i})`);

export function TableView({ table }: { table: ResultTable }) {
  return (
    <div className="space-y-2">
      {table.caption && <p className="text-xs text-muted">{table.caption}</p>}
      <div className="overflow-x-auto rounded-lg border border-border">
        <table className="w-full text-left text-xs">
          <thead className="bg-surface-2"><tr>{table.columns.map((c) => <th key={c} scope="col" className="whitespace-nowrap px-3 py-2 font-medium">{c}</th>)}</tr></thead>
          <tbody>{table.rows.map((r, i) => (
            <tr key={i} className="border-t border-border">{r.map((c, j) => j === 0
              ? <th key={j} scope="row" className="min-w-44 px-3 py-1.5 font-medium">{c}</th>
              : <td key={j} className="whitespace-nowrap px-3 py-1.5 tabular-nums">{c}</td>)}</tr>
          ))}</tbody>
        </table>
      </div>
      {table.notes.map((n) => <p key={n} className="text-xs text-muted">{n}</p>)}
    </div>
  );
}

/** Grouped bars: metrics on the x axis, one bar per model (fixed colour order, never re-cycled), ±1 std whiskers. */
function CardChart({ card }: { card: ResultCard }) {
  const series = card.series.slice(0, SERIES.length);
  const data = card.metrics.map((m) => {
    const row: Record<string, number | string> = { metric: m.label };
    series.forEach((s) => {
      const v = s.values[m.key];
      if (v) { row[s.model] = v.mean; row[`${s.model}_std`] = v.std; }
    });
    return row;
  });
  return (
    <div className="h-64" role="img" aria-label={`${card.title}: chart of the table below`}>
      <ResponsiveContainer>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2}>
          <CartesianGrid vertical={false} stroke="var(--color-border)" />
          <XAxis dataKey="metric" tick={{ fill: "var(--color-muted)", fontSize: 11 }} axisLine={false} tickLine={false} />
          <YAxis domain={[0, 1]} tick={{ fill: "var(--color-muted)", fontSize: 11 }} axisLine={false} tickLine={false} width={32} />
          <Tooltip cursor={{ fill: "var(--color-surface-2)" }} formatter={(v) => Number(v).toFixed(3)}
            contentStyle={{ background: "var(--color-surface)", border: "1px solid var(--color-border)", borderRadius: 10, color: "var(--color-fg)" }} />
          <Legend wrapperStyle={{ fontSize: 11 }} iconType="square"
            formatter={(value: string) => <span className="text-fg">{value}</span>} />
          {series.map((s, i) => (
            <Bar key={s.model} dataKey={s.model} name={s.label} fill={SERIES[i]} radius={[4, 4, 0, 0]} isAnimationActive={false}>
              <ErrorBar dataKey={`${s.model}_std`} width={3} stroke="var(--color-fg)" strokeOpacity={0.5} />
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Evaluation() {
  const [res, setRes] = useState<ResultsPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.results().then(setRes).catch((e) => setError((e as Error).message)); }, []);
  return (
    <main className="mx-auto max-w-6xl space-y-6 px-6 py-8">
      <header className="flex flex-wrap items-center gap-3">
        <Button variant="ghost" size="icon" onClick={() => navigate("/")} aria-label="Back"><ArrowLeft className="h-4 w-4" aria-hidden /></Button>
        <div className="flex-1">
          <h1 className="text-2xl font-semibold tracking-tight">Evaluation</h1>
          <p className="text-sm text-muted">Every number below is read from <code>results/</code>, produced by <code>make experiments-tiny</code>.</p>
        </div>
        <ModelReviewsMenu />
        <ThemeToggle />
      </header>
      <p className="flex items-center gap-2 rounded-xl border border-warn/40 bg-warn/10 px-4 py-3 text-sm">
        <FlaskConical className="h-4 w-4 shrink-0 text-warn" aria-hidden />
        <span><b>Tiny CPU models.</b> These runs check that each model trains and is measured correctly; the full models (SciBERT, BGE, Qwen3-4B QLoRA, DeBERTa-v3) are planned for a GPU and are not shown here.
          {res?.run_info.seeds && ` Seeds: ${res.run_info.seeds.join(", ")}.`}</span>
      </p>
      {error && <p role="alert" className="text-sm text-bad">{error}</p>}
      {!res && !error && <div className="grid gap-6 lg:grid-cols-2"><Skeleton className="h-96" /><Skeleton className="h-96" /></div>}
      {res && res.cards.length === 0 && <p className="text-sm text-muted">No results yet: run <code>make experiments-tiny</code> and <code>make figures</code>.</p>}
      {res && (
        <>
          <div className="grid gap-6 lg:grid-cols-2">
            {res.cards.map((c) => (
              <section key={c.key} className="card space-y-4 p-5" aria-labelledby={`card-${c.key}`}>
                <h2 id={`card-${c.key}`} className="font-semibold">{c.title}</h2>
                <CardChart card={c} />
                <TableView table={c.table} />
              </section>
            ))}
          </div>
          {res.extra_tables.length > 0 && (
            <section className="space-y-4">
              <h2 className="text-lg font-semibold">More tables</h2>
              <div className="grid gap-6 lg:grid-cols-2">
                {res.extra_tables.map((t) => <div key={t.key} className="card p-5"><TableView table={t.table} /></div>)}
              </div>
            </section>
          )}
          {res.figures.length > 0 && (
            <section className="space-y-4">
              <h2 className="text-lg font-semibold">Figures</h2>
              <div className="grid gap-6 md:grid-cols-2">
                {res.figures.map((f) => (
                  <figure key={f} className="card overflow-hidden bg-white p-3">
                    <img src={api.figureUrl(f)} alt={`Result figure ${f.replace(".png", "").replace(/_/g, " ")}`} loading="lazy" className="w-full" />
                    <figcaption className="mt-2 text-xs text-neutral-600">{f}</figcaption>
                  </figure>
                ))}
              </div>
            </section>
          )}
        </>
      )}
    </main>
  );
}
