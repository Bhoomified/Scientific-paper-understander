import { roleColor, roleOf } from "@/lib/roles";
import { cn } from "@/lib/utils";
import { usePaper } from "./PaperContext";
import { RoleTag } from "./RoleTag";
import { Tooltip } from "./ui/tooltip";

/** ``P12``: hover previews the paragraph, click scrolls the paper panel to it and highlights it. */
export function CitationChip({ id }: { id: string }) {
  const { byId, active, select } = usePaper();
  const p = byId[id];
  const role = roleOf(p);
  const preview = p ? (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-3">
        <span className="font-semibold">{id} · {p.section || "no section"} · p.{p.page}</span>
        <RoleTag role={role} />
      </div>
      <p className="leading-relaxed text-muted">{p.text.length > 320 ? `${p.text.slice(0, 320)}…` : p.text}</p>
    </div>
  ) : `${id} is not a paragraph of this paper`;
  return (
    <Tooltip content={preview}>
      <button type="button" onClick={() => p && select(id)} aria-pressed={active === id}
        aria-label={`Show paragraph ${id}`} disabled={!p}
        className={cn("inline-flex items-center gap-1 rounded-md border border-border bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] font-medium transition-colors duration-150 hover:border-accent",
          active === id && "border-accent bg-accent-soft")}>
        <span className="h-2 w-2 rounded-full" style={{ background: roleColor(role) }} aria-hidden />
        {id}
      </button>
    </Tooltip>
  );
}

export const Cites = ({ ids }: { ids: string[] }) =>
  ids.length ? <span className="inline-flex flex-wrap gap-1">{ids.map((id) => <CitationChip key={id} id={id} />)}</span> : null;
