import { ArrowLeft, Presentation } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { Button } from "@/components/ui/button";
import { navigate } from "@/lib/router";
import { cn } from "@/lib/utils";
import { ModelReviewsMenu } from "./ModelReviewsMenu";
import { usePresentationMode } from "./presentation";

export type ReviewNavItem = { id: string; label: string };

/** Scroll-spy: the section whose top has most recently passed the upper third of the viewport is active. */
export function useScrollSpy(ids: string[]): string | null {
  const [active, setActive] = useState<string | null>(ids[0] ?? null);
  useEffect(() => {
    const els = ids.map((id) => document.getElementById(id)).filter((e): e is HTMLElement => !!e);
    if (!els.length || typeof IntersectionObserver === "undefined") return;
    const visible = new Map<string, boolean>();
    const obs = new IntersectionObserver((entries) => {
      for (const e of entries) visible.set(e.target.id, e.isIntersecting);
      const first = ids.find((id) => visible.get(id));
      if (first) setActive(first);
    }, { rootMargin: "-15% 0px -60% 0px" });
    els.forEach((el) => obs.observe(el));
    return () => obs.disconnect();
  }, [ids]);
  return active;
}

export function SectionNav({ items, active, onJump }: { items: ReviewNavItem[]; active: string | null; onJump: (id: string) => void }) {
  return (
    <nav aria-label="Sections" className="text-sm">
      <ol className="space-y-0.5">
        {items.map((it, i) => (
          <li key={it.id}>
            <a href={`#${it.id}`} aria-current={active === it.id ? "true" : undefined}
              onClick={(e) => { e.preventDefault(); onJump(it.id); }}
              className={cn("flex items-baseline gap-2 rounded-lg px-3 py-1.5 transition-colors duration-150 hover:bg-surface-2",
                active === it.id ? "bg-accent-soft font-medium text-fg" : "text-muted")}>
              <span className="w-4 shrink-0 text-xs tabular-nums">{i + 1}</span>{it.label}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}

/** Shared frame of every model review page: header, sticky section navigator, presentation mode. */
export function ReviewLayout({ model, title, subtitle, badges, nav, children }: {
  model: string; title: string; subtitle: ReactNode; badges?: ReactNode; nav: ReviewNavItem[]; children: ReactNode;
}) {
  const [presenting, setPresenting] = usePresentationMode();
  const active = useScrollSpy(nav.map((n) => n.id));
  const jump = (id: string) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
    window.history.replaceState({}, "", `#${id}`);
    el.focus({ preventScroll: true });
  };
  useEffect(() => {
    const id = window.location.hash.slice(1);
    if (id) requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ block: "start" }));
  }, []);
  return (
    <div className="min-h-full">
      <header className="sticky top-0 z-40 border-b border-border bg-bg/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-6 py-3">
          <div className="flex min-w-0 items-center gap-3">
            <Button variant="ghost" size="icon" aria-label="Back to PaperTrace" onClick={() => navigate("/")}><ArrowLeft className="h-4 w-4" aria-hidden /></Button>
            <nav aria-label="Breadcrumb" className="min-w-0 text-sm">
              <ol className="flex items-center gap-1.5 text-muted">
                <li className="pm-hide"><a href="/" onClick={(e) => { e.preventDefault(); navigate("/"); }} className="hover:text-fg">PaperTrace</a></li>
                <li className="pm-hide" aria-hidden>/</li>
                <li className="pm-hide">Model reviews</li>
                <li className="pm-hide" aria-hidden>/</li>
                <li className="truncate font-medium text-fg" aria-current="page">{title}</li>
              </ol>
            </nav>
          </div>
          <div className="flex items-center gap-1">
            <div className="pm-hide flex items-center gap-1">
              <button type="button" onClick={() => navigate("/evaluation")} className="rounded-lg px-3 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg">Evaluation</button>
              <ModelReviewsMenu current={model} />
            </div>
            <Button variant={presenting ? "primary" : "ghost"} size="sm" aria-pressed={presenting} onClick={() => setPresenting(!presenting)}>
              <Presentation className="h-4 w-4" aria-hidden />Presentation mode
            </Button>
            <ThemeToggle />
          </div>
        </div>
      </header>
      <div className="mx-auto grid max-w-7xl gap-10 px-6 py-10 lg:grid-cols-[13rem_minmax(0,1fr)]">
        <aside className="lg:sticky lg:top-20 lg:self-start">
          <div className="space-y-4">
            <div className="pm-hide space-y-1 px-3">
              <p className="text-xs font-semibold uppercase tracking-wider text-muted">Review 2</p>
              <p className="text-sm font-medium">{title}</p>
            </div>
            <SectionNav items={nav} active={active} onJump={jump} />
          </div>
        </aside>
        <main className="min-w-0 space-y-14">
          <div className="space-y-3">
            <h1 className="text-3xl font-semibold tracking-tight">{title}</h1>
            <div className="max-w-3xl text-[0.95rem] leading-relaxed text-muted">{subtitle}</div>
            {badges && <div className="flex flex-wrap gap-2">{badges}</div>}
          </div>
          {children}
        </main>
      </div>
    </div>
  );
}
