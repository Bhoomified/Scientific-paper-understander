import { roleColor, roleOf } from "@/lib/roles";
import type { Paragraph } from "@/lib/types";

/** Overlay boxes for the selected paragraph on one PDF page (boxes are normalised to the page size). */
export function PageHighlights({ paragraph, page }: { paragraph: Paragraph | null; page: number }) {
  if (!paragraph) return null;
  const color = roleColor(roleOf(paragraph));
  const boxes = paragraph.boxes.filter((b) => b[0] === page);
  return (
    <>
      {boxes.map(([, x0, y0, x1, y1], i) => (
        <div key={i} data-testid="pdf-highlight" data-paragraph={paragraph.id}
          className="pointer-events-none absolute rounded-md ring-2 transition-opacity duration-200"
          style={{
            left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%`,
            background: `color-mix(in oklab, ${color} 22%, transparent)`,
            ["--tw-ring-color" as string]: color,
          }} />
      ))}
    </>
  );
}
