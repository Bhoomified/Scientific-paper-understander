import type { TrustCounts } from "@/lib/types";
import { STATUS } from "./StatusBadge";

/** Verified / rewritten / withheld / not-checked counts for the claims checked so far, as labelled bars. */
export function TrustOverview({ trust }: { trust: TrustCounts }) {
  const rows = [
    { key: "supported" as const, n: trust.verified, color: "var(--color-good)" },
    { key: "rewritten" as const, n: trust.rewritten, color: "color-mix(in oklab, var(--color-good) 55%, var(--color-surface-2))" },
    { key: "withheld" as const, n: trust.withheld, color: "var(--color-warn)" },
    { key: "unverified" as const, n: trust.unverified, color: "var(--color-muted)" },
  ].filter((r) => r.key !== "unverified" || r.n > 0);
  const total = rows.reduce((s, r) => s + r.n, 0);
  return (
    <figure className="space-y-2" aria-label="Claim trust overview">
      {rows.map((r) => {
        const S = STATUS[r.key];
        return (
          <div key={r.key} className="grid grid-cols-[9rem_1fr_2rem] items-center gap-3 text-sm">
            <span className="flex items-center gap-1.5"><S.icon className="h-4 w-4" style={{ color: r.color }} aria-hidden />{S.label}</span>
            <span className="h-2 overflow-hidden rounded-full bg-surface-2" aria-hidden>
              <span className="block h-full rounded-full transition-all duration-300" style={{ width: `${total ? (100 * r.n) / total : 0}%`, background: r.color }} />
            </span>
            <span className="text-right font-medium tabular-nums">{r.n}</span>
          </div>
        );
      })}
      <figcaption className="text-xs text-muted">Source: M4 (or the chosen verifier) on every factual claim of the levels generated so far.</figcaption>
    </figure>
  );
}
