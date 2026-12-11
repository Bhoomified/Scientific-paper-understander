import { useState } from "react";
import { Segmented } from "@/components/ui/segmented";
import { ROLE_META } from "@/lib/roles";
import type { ReviewConfusion } from "@/lib/types";
import { cn } from "@/lib/utils";

const VARIANT_LABEL: Record<string, string> = { tiny_context: "With context BiLSTM", tiny_no_context: "Without context BiLSTM" };

/** Rows are the gold role, columns the predicted role; the diagonal is correct. Cells show a number, not only a shade. */
export function ConfusionMatrix({ confusion, seed }: { confusion: ReviewConfusion[]; seed: number | null }) {
  const [variant, setVariant] = useState(confusion.find((c) => c.variant === "tiny_context")?.variant ?? confusion[0]?.variant ?? "");
  const [mode, setMode] = useState<"counts" | "normalised">("counts");
  const cm = confusion.find((c) => c.variant === variant);
  if (!cm) return <p className="text-sm text-muted">Not available: no confusion matrix in results/.</p>;
  const rowSums = cm.matrix.map((r) => r.reduce((a, b) => a + b, 0));
  const max = Math.max(...cm.matrix.flat());
  return (
    <div className="space-y-4" data-testid="confusion">
      <div className="flex flex-wrap items-center gap-3">
        <Segmented label="Model variant" layoutId="cm-variant" value={variant} onChange={setVariant}
          segments={confusion.map((c) => ({ value: c.variant, label: VARIANT_LABEL[c.variant] ?? c.variant }))} />
        <Segmented label="Cell values" layoutId="cm-mode" value={mode} onChange={(v) => setMode(v as typeof mode)}
          segments={[{ value: "counts", label: "Counts" }, { value: "normalised", label: "Row-normalised" }]} />
      </div>
      <div className="overflow-x-auto">
        <table className="border-separate border-spacing-1 text-sm" aria-label={`Confusion matrix, ${VARIANT_LABEL[variant] ?? variant}, ${mode}`}>
          <thead>
            <tr>
              <th scope="col" className="px-2 text-left text-xs font-medium text-muted">gold ↓ / predicted →</th>
              {cm.labels.map((l) => (
                <th key={l} scope="col" className="px-1 text-xs font-medium">
                  <span className="flex flex-col items-center gap-1">
                    <span className="h-1.5 w-8 rounded-full" style={{ background: ROLE_META[l].color }} aria-hidden />{ROLE_META[l].label}
                  </span>
                </th>
              ))}
              <th scope="col" className="px-2 text-xs font-medium text-muted">total</th>
            </tr>
          </thead>
          <tbody>
            {cm.matrix.map((row, i) => (
              <tr key={cm.labels[i]}>
                <th scope="row" className="whitespace-nowrap px-2 text-left text-xs font-medium">
                  <span className="mr-1.5 inline-block h-2.5 w-2.5 rounded-sm align-middle" style={{ background: ROLE_META[cm.labels[i]].color }} aria-hidden />
                  {ROLE_META[cm.labels[i]].label}
                </th>
                {row.map((v, j) => {
                  const share = rowSums[i] ? v / rowSums[i] : 0;
                  const intensity = mode === "counts" ? (max ? v / max : 0) : share;
                  const diag = i === j;
                  return (
                    <td key={j} data-testid={`cm-${i}-${j}`}
                      title={`gold ${cm.labels[i]}, predicted ${cm.labels[j]}: ${v} of ${rowSums[i]} (${(share * 100).toFixed(1)}%)`}
                      className={cn("h-12 w-20 rounded-md text-center tabular-nums transition-colors duration-150", diag && "font-semibold ring-1 ring-inset ring-fg/20")}
                      style={{ background: `color-mix(in oklab, ${diag ? "var(--color-accent)" : "var(--color-warn)"} ${Math.round(intensity * 70)}%, var(--color-surface-2))` }}>
                      {mode === "counts" ? v : `${(share * 100).toFixed(1)}%`}
                    </td>
                  );
                })}
                <td className="px-2 text-center text-xs tabular-nums text-muted">{rowSums[i]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-muted">
        Diagonal cells (outlined, purple) are correct predictions; orange cells are errors. Seed {seed ?? "not available"} of the test split; the per-class F1 above averages three seeds.
      </p>
    </div>
  );
}
