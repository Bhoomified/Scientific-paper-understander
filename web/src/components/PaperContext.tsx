import { createContext, useContext, useMemo, useState, type ReactNode } from "react";
import type { Paper, Paragraph } from "@/lib/types";

interface PaperState {
  paper: Paper;
  byId: Record<string, Paragraph>;
  active: string | null;
  /** Select a cited paragraph: the paper panel scrolls to it and highlights it in its role colour. */
  select: (id: string | null) => void;
}

const Ctx = createContext<PaperState | null>(null);

export function PaperProvider({ paper, children }: { paper: Paper; children: ReactNode }) {
  const [active, setActive] = useState<string | null>(null);
  const value = useMemo<PaperState>(() => ({
    paper,
    byId: Object.fromEntries(paper.paragraphs.map((p) => [p.id, p])),
    active,
    select: setActive,
  }), [paper, active]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function usePaper(): PaperState {
  const v = useContext(Ctx);
  if (!v) throw new Error("usePaper must be used inside <PaperProvider>");
  return v;
}
