import * as TG from "@radix-ui/react-toggle-group";
import type { LucideIcon } from "lucide-react";
import { motion } from "framer-motion";
import { cn } from "@/lib/utils";

export interface Segment { value: string; label: string; icon?: LucideIcon; disabled?: boolean; hint?: string }

/** Segmented control (single choice) with a sliding highlight. */
export function Segmented({ value, onChange, segments, label, layoutId, className }: {
  value: string; onChange: (v: string) => void; segments: Segment[]; label: string; layoutId: string; className?: string;
}) {
  return (
    <TG.Root type="single" value={value} aria-label={label} onValueChange={(v) => v && onChange(v)}
      className={cn("inline-flex rounded-xl border border-border bg-surface-2 p-1", className)}>
      {segments.map((s) => (
        <TG.Item key={s.value} value={s.value} aria-label={s.label} title={s.hint}
          className="relative flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium text-muted transition-colors duration-150 data-[state=on]:text-fg hover:text-fg">
          {value === s.value && (
            <motion.span layoutId={layoutId} className="absolute inset-0 rounded-lg bg-surface shadow-sm ring-1 ring-border"
              transition={{ type: "spring", duration: 0.25, bounce: 0.15 }} />
          )}
          <span className="relative flex items-center gap-2">
            {s.icon && <s.icon className="h-4 w-4" aria-hidden />}
            {s.label}
            {s.disabled && <span className="rounded bg-surface-2 px-1 text-[10px] uppercase tracking-wide text-muted">LLM</span>}
          </span>
        </TG.Item>
      ))}
    </TG.Root>
  );
}
