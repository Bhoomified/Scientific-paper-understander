import { useCallback, useRef, useState, type ReactNode } from "react";

/** Two resizable panes (drag or arrow keys on the handle). */
export function Splitter({ left, right, initial = 0.55 }: { left: ReactNode; right: ReactNode; initial?: number }) {
  const [ratio, setRatio] = useState(initial);
  const box = useRef<HTMLDivElement>(null);
  const clamp = (r: number) => Math.min(0.75, Math.max(0.3, r));
  const onPointerDown = useCallback((e: React.PointerEvent) => {
    const el = box.current;
    if (!el) return;
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
    const move = (ev: PointerEvent) => {
      const rect = el.getBoundingClientRect();
      setRatio(clamp((ev.clientX - rect.left) / rect.width));
    };
    const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up); };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  }, []);
  return (
    <div ref={box} className="flex h-full min-h-0">
      <div className="min-w-0 overflow-y-auto" style={{ flexBasis: `${ratio * 100}%` }}>{left}</div>
      <div role="separator" aria-orientation="vertical" aria-label="Resize panels" tabIndex={0}
        aria-valuenow={Math.round(ratio * 100)} aria-valuemin={30} aria-valuemax={75}
        onPointerDown={onPointerDown}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setRatio((r) => clamp(r - 0.05));
          if (e.key === "ArrowRight") setRatio((r) => clamp(r + 0.05));
        }}
        className="group relative w-2 shrink-0 cursor-col-resize">
        <span className="absolute inset-y-0 left-1/2 w-px -translate-x-1/2 bg-border transition-colors group-hover:bg-accent group-focus-visible:bg-accent" />
      </div>
      <div className="min-w-0 flex-1 border-l border-transparent">{right}</div>
    </div>
  );
}
