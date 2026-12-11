import { ChevronDown, Microscope } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { navigate } from "@/lib/router";
import { cn } from "@/lib/utils";

/** Review pages that exist, then the ones the same template will hold later (not built yet). */
export const REVIEW_PAGES = [
  { id: "m1", label: "M1 Role Classifier", path: "/review/m1", ready: true },
  { id: "m2", label: "M2 Evidence Retriever", path: "", ready: false },
  { id: "m3", label: "M3 Explanation Generator", path: "", ready: false },
  { id: "m4", label: "M4 Claim Verifier", path: "", ready: false },
];

/** "Model reviews" menu: a disclosure button with a list; Escape or a click outside closes it. */
export function ModelReviewsMenu({ current }: { current?: string }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => { if (!root.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);
  return (
    <div className="relative" ref={root}>
      <button type="button" aria-expanded={open} aria-haspopup="true" onClick={() => setOpen((o) => !o)}
        className={cn("inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm hover:bg-surface-2",
          current ? "text-fg" : "text-muted hover:text-fg")}>
        <Microscope className="h-4 w-4" aria-hidden />Model reviews<ChevronDown className="h-3.5 w-3.5" aria-hidden />
      </button>
      {open && (
        <ul className="card absolute right-0 z-50 mt-2 w-64 p-1.5" aria-label="Model review pages">
          {REVIEW_PAGES.map((p) => (
            <li key={p.id}>
              {p.ready ? (
                <a href={p.path} aria-current={current === p.id ? "page" : undefined}
                  onClick={(e) => { e.preventDefault(); setOpen(false); navigate(p.path); }}
                  className={cn("flex items-center justify-between rounded-lg px-3 py-2 text-sm hover:bg-surface-2",
                    current === p.id && "bg-accent-soft")}>
                  {p.label}
                </a>
              ) : (
                <span className="flex items-center justify-between rounded-lg px-3 py-2 text-sm text-muted" aria-disabled="true">
                  {p.label}<span className="text-[11px]">later</span>
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
