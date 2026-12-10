import { BookOpen, Cog, FlaskConical, MoreHorizontal, Target, type LucideIcon } from "lucide-react";
import type { Paragraph, Role } from "./types";

export const ROLES: Role[] = ["background", "objective", "method", "result", "other"];

export const ROLE_META: Record<Role, { label: string; color: string; icon: LucideIcon; letter: string }> = {
  background: { label: "Background", color: "var(--color-role-background)", icon: BookOpen, letter: "B" },
  objective: { label: "Objective", color: "var(--color-role-objective)", icon: Target, letter: "O" },
  method: { label: "Method", color: "var(--color-role-method)", icon: Cog, letter: "M" },
  result: { label: "Result", color: "var(--color-role-result)", icon: FlaskConical, letter: "R" },
  other: { label: "Other", color: "var(--color-role-other)", icon: MoreHorizontal, letter: "·" },
};

export function roleOf(p: Pick<Paragraph, "role_probs"> | null | undefined): Role | null {
  if (!p?.role_probs) return null;
  let best: Role | null = null;
  let bestP = -1;
  for (const r of ROLES) {
    const v = p.role_probs[r] ?? 0;
    if (v > bestP) {
      best = r;
      bestP = v;
    }
  }
  return best;
}

export const roleColor = (role: Role | null) => (role ? ROLE_META[role].color : "var(--color-role-other)");
