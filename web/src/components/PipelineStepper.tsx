import { AlertTriangle, Check, Loader2 } from "lucide-react";
import type { StageStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

export const STAGES = [
  { key: "parse", label: "Parse" },
  { key: "roles", label: "Roles" },
  { key: "retrieve", label: "Retrieve" },
  { key: "generate", label: "Generate" },
  { key: "verify", label: "Verify" },
];

export function PipelineStepper({ status, details }: { status: Record<string, StageStatus>; details?: Record<string, string> }) {
  return (
    <ol className="flex flex-wrap items-center gap-2" aria-label="Pipeline progress">
      {STAGES.map((s, i) => {
        const st = status[s.key] ?? "pending";
        return (
          <li key={s.key} className="flex items-center gap-2" aria-current={st === "running" ? "step" : undefined}>
            <span title={details?.[s.key]}
              className={cn("flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium ring-1 transition-colors duration-200",
                st === "done" && "bg-good/10 text-good ring-good/30",
                st === "running" && "bg-accent-soft text-accent ring-accent/40",
                st === "error" && "bg-bad/10 text-bad ring-bad/30",
                st === "pending" && "text-muted ring-border")}>
              {st === "done" && <Check className="h-3.5 w-3.5" aria-hidden />}
              {st === "running" && <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />}
              {st === "error" && <AlertTriangle className="h-3.5 w-3.5" aria-hidden />}
              {s.label}
              <span className="sr-only">: {st}</span>
            </span>
            {i < STAGES.length - 1 && <span className="h-px w-3 bg-border" aria-hidden />}
          </li>
        );
      })}
    </ol>
  );
}
