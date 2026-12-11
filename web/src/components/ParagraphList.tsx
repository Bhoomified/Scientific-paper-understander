import { useEffect, useRef } from "react";
import { roleColor, roleOf } from "@/lib/roles";
import { cn } from "@/lib/utils";
import { usePaper } from "./PaperContext";
import { RoleTag } from "./RoleTag";

/** The paper as parsed paragraphs; the selected one is scrolled into view and highlighted in its role colour. */
export function ParagraphList() {
  const { paper, active, select } = usePaper();
  const refs = useRef<Record<string, HTMLElement | null>>({});
  useEffect(() => {
    if (active) refs.current[active]?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [active]);
  const heads = paper.paragraphs.map((p, i) => (i === 0 || p.section !== paper.paragraphs[i - 1].section ? p.section : ""));
  return (
    <div className="space-y-2 p-5" data-testid="paragraph-list">
      {paper.paragraphs.map((p, i) => {
        const role = roleOf(p);
        const head = heads[i];
        const isActive = active === p.id;
        return (
          <div key={p.id}>
            {head && <h3 className="mb-2 mt-5 text-xs font-semibold uppercase tracking-wide text-muted">{head}</h3>}
            <article ref={(el) => { refs.current[p.id] = el; }} id={`para-${p.id}`} data-active={isActive || undefined}
              onClick={() => select(p.id)}
              className={cn("cursor-pointer rounded-xl border-l-4 px-4 py-3 text-sm leading-relaxed transition-colors duration-200",
                isActive ? "bg-surface-2 ring-2" : "hover:bg-surface-2/60")}
              style={{ borderColor: roleColor(role), ...(isActive ? { ["--tw-ring-color" as string]: roleColor(role) } : {}) }}>
              <div className="mb-1 flex items-center gap-3 text-xs text-muted">
                <span className="font-mono font-semibold text-fg">{p.id}</span>
                <span>p.{p.page}</span>
                <RoleTag role={role} />
              </div>
              {p.text}
            </article>
          </div>
        );
      })}
    </div>
  );
}
