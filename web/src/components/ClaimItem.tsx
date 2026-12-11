import type { Claim } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Cites } from "./CitationChip";
import { usePaper } from "./PaperContext";
import { StatusBadge } from "./StatusBadge";

/** A factual statement: text, verification badge (score on hover) and citation chips. Clicking the text opens
 *  its first cited paragraph. */
export function ClaimItem({ claim, className, as: Tag = "li" }: { claim: Claim; className?: string; as?: "li" | "div" }) {
  const { select } = usePaper();
  return (
    <Tag className={cn("group flex flex-col gap-2 rounded-xl p-3 transition-colors duration-150 hover:bg-surface-2", className)}>
      <button type="button" className="text-left leading-relaxed" onClick={() => claim.cites[0] && select(claim.cites[0])}>
        {claim.text}
      </button>
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge claim={claim} />
        <Cites ids={claim.cites} />
      </div>
    </Tag>
  );
}
