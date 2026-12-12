import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, LabelList, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ROLE_META, ROLES } from "@/lib/roles";
import type { ReviewCurve, ReviewSplit, ReviewSummaryRow, Role } from "@/lib/types";

const axis = { fill: "var(--color-muted)", fontSize: 12 };
const tooltipStyle = { background: "var(--color-surface)", border: "1px solid var(--color-border)", borderRadius: 10, color: "var(--color-fg)" };
const SHORT: Record<string, string> = {
  "Majority class": "Majority", "TF-IDF + logistic regression": "TF-IDF + LR",
  "Tiny M1 (no context BiLSTM)": "Tiny, no context", "Tiny M1 (with context BiLSTM)": "Tiny + context",
};
const legendText = (value: string) => <span className="text-fg">{value}</span>;

/** One metric for each implemented method, mean with ±1 std whiskers; the best method is drawn in the accent. */
export function MethodMetricChart({ rows, metric, label, best }: { rows: ReviewSummaryRow[]; metric: string; label: string; best: string | null }) {
  const data = rows.map((r) => ({ model: r.model, name: r.label, mean: r.metrics[metric]?.mean ?? null, std: r.metrics[metric]?.std ?? 0 }));
  return (
    <figure className="space-y-2" data-testid={`chart-${metric}`}>
      <figcaption className="text-sm font-medium">{label} on the CSAbstruct test split (mean ± std, 3 seeds)</figcaption>
      <div className="h-72" role="img" aria-label={`${label} per method: ${data.map((d) => `${d.name} ${d.mean?.toFixed(3) ?? "not available"}`).join(", ")}`}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 24, right: 8, bottom: 8, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--color-border)" />
            <XAxis dataKey="name" tick={axis} axisLine={false} tickLine={false} interval={0} height={48}
              tickFormatter={(v: string) => SHORT[v] ?? v} />
            <YAxis domain={[0, 1]} tick={axis} axisLine={false} tickLine={false} width={36} />
            <Tooltip cursor={{ fill: "var(--color-surface-2)" }} contentStyle={tooltipStyle}
              formatter={(v, _n, item) => [`${Number(v).toFixed(3)} ± ${Number((item.payload as { std: number }).std).toFixed(3)}`, label]} />
            <Bar dataKey="mean" radius={[4, 4, 0, 0]} isAnimationActive={false} maxBarSize={72}>
              {data.map((d) => <Cell key={d.model} fill={d.model === best ? "var(--color-accent)" : "var(--color-role-other)"} />)}
              <ErrorBar dataKey="std" width={6} stroke="var(--color-fg)" strokeOpacity={0.6} />
              <LabelList dataKey="mean" position="top" offset={10} formatter={(v) => (v == null ? "" : Number(v).toFixed(3))}
                style={{ fill: "var(--color-fg)", fontSize: 12, fontWeight: 600 }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}

/** Per-class F1, with vs without the context BiLSTM (two series, fixed colours). */
export function PerClassChart({ withCtx, withoutCtx }: { withCtx?: ReviewSummaryRow; withoutCtx?: ReviewSummaryRow }) {
  const data = ROLES.map((r) => ({
    role: ROLE_META[r].label,
    with: withCtx?.metrics[`f1_${r}`]?.mean ?? null, withStd: withCtx?.metrics[`f1_${r}`]?.std ?? 0,
    without: withoutCtx?.metrics[`f1_${r}`]?.mean ?? null, withoutStd: withoutCtx?.metrics[`f1_${r}`]?.std ?? 0,
  }));
  return (
    <figure className="space-y-2" data-testid="chart-per-class">
      <figcaption className="text-sm font-medium">F1 per role (mean ± std, 3 seeds)</figcaption>
      <div className="h-72" role="img" aria-label="Per-role F1 with and without the context BiLSTM">
        <ResponsiveContainer>
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: 0 }} barGap={2}>
            <CartesianGrid vertical={false} stroke="var(--color-border)" />
            <XAxis dataKey="role" tick={axis} axisLine={false} tickLine={false} />
            <YAxis domain={[0, 1]} tick={axis} axisLine={false} tickLine={false} width={36} />
            <Tooltip cursor={{ fill: "var(--color-surface-2)" }} contentStyle={tooltipStyle} formatter={(v) => Number(v).toFixed(3)} />
            <Legend iconType="square" wrapperStyle={{ fontSize: 12 }} formatter={legendText} itemSorter={null} />
            <Bar dataKey="without" name="Without context BiLSTM" fill="var(--color-role-other)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
              <ErrorBar dataKey="withoutStd" width={4} stroke="var(--color-fg)" strokeOpacity={0.5} />
            </Bar>
            <Bar dataKey="with" name="With context BiLSTM" fill="var(--color-accent)" radius={[4, 4, 0, 0]} isAnimationActive={false}>
              <ErrorBar dataKey="withStd" width={4} stroke="var(--color-fg)" strokeOpacity={0.5} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}

/** Share of each role in each split: one 100% bar per split, segments in the role colours. */
export function ClassShareChart({ splits }: { splits: ReviewSplit[] }) {
  const data = splits.map((s) => ({ split: s.split, ...Object.fromEntries(ROLES.map((r) => [r, s.shares[r] ?? 0])) }));
  return (
    <figure className="space-y-2" data-testid="chart-class-share">
      <figcaption className="text-sm font-medium">Share of sentences per role, by split</figcaption>
      <div className="h-48" role="img" aria-label={`Role shares: ${splits.map((s) => `${s.split}: ${ROLES.map((r) => `${r} ${((s.shares[r] ?? 0) * 100).toFixed(1)}%`).join(", ")}`).join("; ")}`}>
        <ResponsiveContainer>
          <BarChart data={data} layout="vertical" margin={{ top: 0, right: 8, bottom: 0, left: 0 }}>
            <XAxis type="number" domain={[0, 1]} tick={axis} axisLine={false} tickLine={false} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
            <YAxis type="category" dataKey="split" tick={axis} axisLine={false} tickLine={false} width={44} />
            <Tooltip cursor={{ fill: "var(--color-surface-2)" }} contentStyle={tooltipStyle} formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
            <Legend iconType="square" wrapperStyle={{ fontSize: 12 }} formatter={legendText} itemSorter={null} />
            {ROLES.map((r) => (
              <Bar key={r} dataKey={r} name={ROLE_META[r].label} stackId="s" fill={ROLE_META[r].color} stroke="var(--color-surface)" strokeWidth={2} isAnimationActive={false}>
                {(r === "background" || r === "method" || r === "result") && (
                  <LabelList dataKey={r} position="center" formatter={(v) => `${Math.round(Number(v) * 100)}%`} style={{ fill: "#fff", fontSize: 11, fontWeight: 600 }} />
                )}
              </Bar>
            ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </figure>
  );
}

type CurveRow = { epoch: number } & Record<string, number | null>;

/** Average over the seeds that reached each epoch (early stopping ends seeds at different epochs). */
export function meanCurve(curves: ReviewCurve[], key: "train_loss" | "dev_loss" | "dev_macro_f1"): { epoch: number; value: number; n: number }[] {
  const acc = new Map<number, number[]>();
  for (const c of curves) for (const p of c.points) { const v = p[key]; if (v !== null) (acc.get(p.epoch) ?? acc.set(p.epoch, []).get(p.epoch)!).push(v); }
  return [...acc.entries()].sort((a, b) => a[0] - b[0]).map(([epoch, vs]) => ({ epoch, value: vs.reduce((x, y) => x + y, 0) / vs.length, n: vs.length }));
}

export function LossCurveChart({ curves, seed }: { curves: ReviewCurve[]; seed: number | "mean" }) {
  const chosen = seed === "mean" ? curves : curves.filter((c) => c.seed === seed);
  const train = meanCurve(chosen, "train_loss");
  const dev = meanCurve(chosen, "dev_loss");
  const epochs = [...new Set([...train, ...dev].map((p) => p.epoch))].sort((a, b) => a - b);
  const data: CurveRow[] = epochs.map((e) => ({
    epoch: e, train: train.find((p) => p.epoch === e)?.value ?? null, dev: dev.find((p) => p.epoch === e)?.value ?? null,
    n: Math.max(train.find((p) => p.epoch === e)?.n ?? 0, dev.find((p) => p.epoch === e)?.n ?? 0),
  }));
  return (
    <div className="h-64" role="img" aria-label={`Training and validation loss per epoch, ${seed === "mean" ? "mean over seeds" : `seed ${seed}`}`} data-testid="chart-loss">
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--color-border)" />
          <XAxis dataKey="epoch" tick={axis} axisLine={false} tickLine={false} label={{ value: "epoch", position: "insideBottomRight", offset: -2, fill: "var(--color-muted)", fontSize: 11 }} />
          <YAxis tick={axis} axisLine={false} tickLine={false} width={40} domain={["auto", "auto"]} tickFormatter={(v) => Number(v).toFixed(2)} />
          <Tooltip contentStyle={tooltipStyle} formatter={(v) => Number(v).toFixed(3)} labelFormatter={(e, p) => `epoch ${e}${seed === "mean" && p?.[0] ? ` (mean of ${(p[0].payload as CurveRow).n} seed(s))` : ""}`} />
          <Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} formatter={legendText} itemSorter={null} />
          <Line type="monotone" dataKey="train" name="Training loss" stroke="var(--color-series-1)" strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} connectNulls />
          <Line type="monotone" dataKey="dev" name="Validation (dev) loss" stroke="var(--color-series-2)" strokeWidth={2} strokeDasharray="6 3" dot={{ r: 4 }} isAnimationActive={false} connectNulls />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export type { Role };
