import * as C from "@radix-ui/react-collapsible";
import { AlertTriangle, ChevronDown } from "lucide-react";
import { useState } from "react";
import type { Claim } from "@/lib/types";
import { Cites } from "./CitationChip";

/** Claims the verifier rejected twice (or that failed a code check): listed, never shown as facts. */
export function WithheldPanel({ claims }: { claims: Claim[] }) {
  const [open, setOpen] = useState(false);
  if (!claims.length) return null;
  return (
    <C.Root open={open} onOpenChange={setOpen} className="card border-dashed">
      <C.Trigger className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left">
        <span className="flex items-center gap-2 text-sm font-medium">
          <AlertTriangle className="h-4 w-4 text-warn" aria-hidden />
          Could not verify ({claims.length})
        </span>
        <ChevronDown className={`h-4 w-4 text-muted transition-transform duration-200 ${open ? "rotate-180" : ""}`} aria-hidden />
      </C.Trigger>
      <C.Content>
        <ul className="space-y-3 px-5 pb-5 text-sm text-muted">
          {claims.map((c, i) => (
            <li key={i} className="space-y-1 border-l-2 border-border pl-3">
              <p className="line-through decoration-muted/40">{c.text}</p>
              <p className="text-xs">
                {c.original_text && c.original_text !== c.text ? `Reason / first draft: ${c.original_text}` : "Rejected by the verifier."}
                {c.score != null && ` Score ${c.score.toFixed(2)}.`}
              </p>
              <Cites ids={c.cites} />
            </li>
          ))}
        </ul>
      </C.Content>
    </C.Root>
  );
}
