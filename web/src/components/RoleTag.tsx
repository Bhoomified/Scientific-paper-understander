import { ROLE_META } from "@/lib/roles";
import type { Role } from "@/lib/types";
import { cn } from "@/lib/utils";

/** Role colour + icon + label, so the role is never carried by colour alone. */
export function RoleTag({ role, className }: { role: Role | null; className?: string }) {
  if (!role) return <span className={cn("text-xs text-muted", className)}>role unknown</span>;
  const m = ROLE_META[role];
  return (
    <span className={cn("inline-flex items-center gap-1.5 text-xs font-medium", className)}>
      <span className="inline-flex h-4 w-4 items-center justify-center rounded" style={{ background: m.color }}>
        <m.icon className="h-3 w-3 text-white" aria-hidden />
      </span>
      {m.label}
    </span>
  );
}

export function RoleLegend({ counts }: { counts?: Partial<Record<Role, number>> }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1" aria-label="Paragraph roles">
      {(Object.keys(ROLE_META) as Role[]).map((r) => (
        <li key={r} className="flex items-center gap-1">
          <RoleTag role={r} />
          {counts && <span className="text-xs text-muted">{counts[r] ?? 0}</span>}
        </li>
      ))}
    </ul>
  );
}
