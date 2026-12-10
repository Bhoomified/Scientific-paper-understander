import { useMemo } from "react";
import { ROLE_META } from "@/lib/roles";
import type { PaperMap } from "@/lib/types";
import { cn } from "@/lib/utils";
import { usePaper } from "./PaperContext";
import { RoleLegend } from "./RoleTag";
import { Tooltip } from "./ui/tooltip";

/** Every paragraph as a block coloured by its M1 role, sized by length; click opens the paragraph. */
export function PaperMapStrip({ map }: { map: PaperMap }) {
  const { active, select } = usePaper();
  const total = useMemo(() => map.blocks.reduce((s, b) => s + Math.max(b.n_words, 20), 0), [map]);
  return (
    <figure className="space-y-3">
      <div className="flex h-14 w-full gap-[2px] overflow-hidden rounded-lg" role="list" aria-label="Paper map: paragraphs by role">
        {map.blocks.map((b) => {
          const meta = b.role ? ROLE_META[b.role] : null;
          return (
            <Tooltip key={b.id} content={<span><b>{b.id}</b> · {meta?.label ?? "role unknown"} · {b.section || "no section"} · p.{b.page}</span>}>
              <button type="button" role="listitem" onClick={() => select(b.id)}
                aria-label={`${b.id}, ${meta?.label ?? "role unknown"}, ${b.section}`}
                className={cn("relative h-full min-w-[3px] transition-all duration-150 hover:brightness-110 focus-visible:z-10",
                  active === b.id && "outline-2 outline-offset-[-2px] outline-fg")}
                style={{ flexGrow: Math.max(b.n_words, 20) / total, background: meta?.color ?? "var(--color-role-other)" }}>
                <span className="absolute inset-x-0 bottom-0.5 hidden text-center text-[9px] font-semibold text-white/90 md:block" aria-hidden>
                  {meta?.letter}
                </span>
              </button>
            </Tooltip>
          );
        })}
      </div>
      <RoleLegend counts={map.role_counts} />
      <figcaption className="text-xs text-muted">
        Source: the PDF parser's paragraphs, each labelled by M1 (rhetorical-role classifier). Width is proportional to length.
      </figcaption>
    </figure>
  );
}
