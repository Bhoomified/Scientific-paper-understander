import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ResultPoint } from "@/lib/types";
import { Cites } from "./CitationChip";

const PROPOSED = "var(--color-role-background)";
const BASELINE = "var(--color-role-other)";

/** One small bar chart per metric (and dataset): proposed method vs baselines. Values passed the in-text check. */
export function ResultsChart({ points }: { points: ResultPoint[] }) {
  if (!points.length) {
    return <p className="rounded-xl border border-dashed border-border p-5 text-sm text-muted">No numeric results could be verified.</p>;
  }
  const groups = new Map<string, ResultPoint[]>();
  for (const p of points) {
    const key = p.dataset ? `${p.metric} · ${p.dataset}` : p.metric;
    groups.set(key, [...(groups.get(key) ?? []), p]);
  }
  return (
    <div className="space-y-6">
      <div className="flex gap-4 text-xs" aria-label="Legend">
        <span className="flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm" style={{ background: PROPOSED }} />Proposed method</span>
        <span className="flex items-center gap-1.5"><span className="h-3 w-3 rounded-sm" style={{ background: BASELINE }} />Baseline / other</span>
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        {[...groups.entries()].map(([title, pts]) => (
          <figure key={title} className="space-y-2">
            <figcaption className="text-sm font-medium">{title}</figcaption>
            <div className="h-48">
              <ResponsiveContainer>
                <BarChart data={pts.map((p) => ({ ...p, name: p.method }))} margin={{ top: 18, right: 8, bottom: 0, left: 0 }} barCategoryGap="25%">
                  <CartesianGrid vertical={false} stroke="var(--color-border)" />
                  <XAxis dataKey="name" tick={{ fill: "var(--color-muted)", fontSize: 11 }} axisLine={false} tickLine={false} interval={0} />
                  <YAxis tick={{ fill: "var(--color-muted)", fontSize: 11 }} axisLine={false} tickLine={false} width={36} />
                  <Tooltip cursor={{ fill: "var(--color-surface-2)" }}
                    contentStyle={{ background: "var(--color-surface)", border: "1px solid var(--color-border)", borderRadius: 10, color: "var(--color-fg)" }}
                    formatter={(_v, _n, item) => [String((item.payload as ResultPoint).value), title]} />
                  <Bar dataKey="numeric" radius={[4, 4, 0, 0]} isAnimationActive={false}>
                    {pts.map((p) => <Cell key={p.method} fill={p.is_proposed ? PROPOSED : BASELINE} />)}
                    <LabelList dataKey="value" position="top" style={{ fill: "var(--color-fg)", fontSize: 11 }} />
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs text-muted">Source: <Cites ids={[...new Set(pts.flatMap((p) => p.cites))]} /></div>
          </figure>
        ))}
      </div>
    </div>
  );
}
