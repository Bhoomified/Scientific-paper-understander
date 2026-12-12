import * as C from "@radix-ui/react-collapsible";
import { ChevronRight, Info } from "lucide-react";
import { useState, type ReactNode } from "react";
import { cn } from "@/lib/utils";

/** One numbered section of a review page; the id is the anchor the section navigator links to. */
export function ReviewSection({ id, index, title, lead, children }: {
  id: string; index: number; title: string; lead?: ReactNode; children: ReactNode;
}) {
  return (
    <section id={id} tabIndex={-1} aria-labelledby={`${id}-title`} className="scroll-mt-20 focus:outline-none space-y-6 border-t border-border pt-10 first:border-t-0 first:pt-0">
      <header className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-wider text-accent">Section {index}</p>
        <h2 id={`${id}-title`} className="text-2xl font-semibold tracking-tight">{title}</h2>
        {lead && <div className="max-w-3xl text-[0.95rem] leading-relaxed text-muted">{lead}</div>}
      </header>
      {children}
    </section>
  );
}

/** A single headline number with its unit, context and source. Missing values read "Not available". */
export function MetricCard({ label, value, hint, emphasis, testId }: {
  label: string; value: ReactNode | null | undefined; hint?: ReactNode; emphasis?: boolean; testId?: string;
}) {
  const missing = value === null || value === undefined || value === "";
  return (
    <div className={cn("card p-4", emphasis && "ring-1 ring-accent/50")} data-testid={testId}>
      <p className="text-xs font-medium text-muted">{label}</p>
      <p className={cn("mt-1 text-2xl font-semibold tabular-nums tracking-tight", missing && "text-base font-medium text-muted")}>
        {missing ? "Not available" : value}
      </p>
      {hint && <p className="mt-1 text-xs leading-relaxed text-muted">{hint}</p>}
    </div>
  );
}

/** "Why?" panel that stays closed until asked; keeps the page scannable for a live presentation. */
export function ExpandableExplainer({ title, children, defaultOpen = false }: {
  title: string; children: ReactNode; defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <C.Root open={open} onOpenChange={setOpen} className="rounded-xl border border-border bg-surface-2/50">
      <C.Trigger className="flex w-full items-center gap-2 rounded-xl px-4 py-3 text-left text-sm font-medium hover:bg-surface-2">
        <ChevronRight className={cn("h-4 w-4 shrink-0 transition-transform duration-200", open && "rotate-90")} aria-hidden />
        {title}
      </C.Trigger>
      <C.Content className="px-4 pb-4 text-sm leading-relaxed text-muted [&_b]:text-fg">{children}</C.Content>
    </C.Root>
  );
}

/** Where a number or claim comes from (a results file, a config, or a paper). */
export function SourceNote({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <p className={cn("flex items-start gap-1.5 text-xs leading-relaxed text-muted", className)}>
      <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />
      <span>Source: {children}</span>
    </p>
  );
}

export function Pill({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "accent" | "warn" | "good" }) {
  const tones = {
    neutral: "border-border text-muted",
    accent: "border-accent/40 bg-accent-soft text-fg",
    warn: "border-warn/50 text-warn",
    good: "border-good/50 text-good",
  } as const;
  return <span className={cn("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium", tones[tone])}>{children}</span>;
}

export const fmt = (v: number | null | undefined, digits = 3) => (v === null || v === undefined ? null : v.toFixed(digits));
export const pm = (mean: number | null | undefined, std: number | null | undefined, digits = 3) =>
  mean === null || mean === undefined ? null : `${mean.toFixed(digits)} ± ${(std ?? 0).toFixed(digits)}`;
