import { AlertTriangle, CheckCircle2, CircleDashed, RefreshCw } from "lucide-react";
import type { Claim, ClaimStatus } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Tooltip } from "./ui/tooltip";

export const STATUS: Record<ClaimStatus, { label: string; icon: typeof CheckCircle2; tone: string; help: string }> = {
  supported: { label: "Verified", icon: CheckCircle2, tone: "text-good bg-good/10 ring-good/30",
    help: "The verifier found this supported by the cited paragraphs." },
  rewritten: { label: "Rewritten", icon: RefreshCw, tone: "text-good bg-good/10 ring-good/30",
    help: "The first wording was rejected; this restatement passed the verifier." },
  withheld: { label: "Could not verify", icon: AlertTriangle, tone: "text-warn bg-warn/10 ring-warn/30",
    help: "The verifier rejected this twice, so it is not shown as a fact." },
  unverified: { label: "Not checked", icon: CircleDashed, tone: "text-muted bg-surface-2 ring-border",
    help: "The verifier is off, so this claim was not checked." },
  error: { label: "Error", icon: AlertTriangle, tone: "text-bad bg-bad/10 ring-bad/30", help: "Generation failed." },
};

export function StatusBadge({ claim, className }: { claim: Pick<Claim, "status" | "score">; className?: string }) {
  const s = STATUS[claim.status];
  const score = claim.score != null ? `Verifier score ${claim.score.toFixed(2)}. ` : "";
  return (
    <Tooltip content={`${score}${s.help}`}>
      <span tabIndex={0} data-status={claim.status}
        className={cn("inline-flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium ring-1", s.tone, className)}>
        <s.icon className="h-3.5 w-3.5" aria-hidden />
        {s.label}
      </span>
    </Tooltip>
  );
}
