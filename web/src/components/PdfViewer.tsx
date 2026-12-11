import { useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/TextLayer.css";
import { api } from "@/lib/api";
import { usePaper } from "./PaperContext";
import { PageHighlights } from "./PageHighlights";
import { Skeleton } from "./ui/skeleton";

// The worker must be configured in the module that renders <Document> (react-pdf requirement).
pdfjs.GlobalWorkerOptions.workerSrc = new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url).toString();

/** PDF.js rendering of the paper; the selected paragraph's boxes are overlaid in its role colour. */
export default function PdfViewer() {
  const { paper, active, byId } = usePaper();
  const [pages, setPages] = useState(0);
  const [width, setWidth] = useState(600);
  const [failed, setFailed] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const pageRefs = useRef<Record<number, HTMLDivElement | null>>({});
  const paragraph = active ? byId[active] ?? null : null;

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(320, Math.floor(e.contentRect.width) - 40)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!paragraph) return;
    const first = paragraph.boxes[0];
    const pageEl = pageRefs.current[first ? first[0] : paragraph.page];
    const container = box.current;
    if (pageEl && container) {
      const y = first ? first[2] * pageEl.clientHeight : 0;
      container.scrollTo({ top: pageEl.offsetTop + y - 80, behavior: "smooth" });
    }
  }, [paragraph]);

  if (failed) return <p className="p-6 text-sm text-muted">The PDF could not be displayed ({failed}). Use the Text tab.</p>;
  return (
    <div ref={box} className="relative h-full overflow-y-auto bg-surface-2/50 p-5" data-testid="pdf-viewer">
      <Document file={api.pdfUrl(paper.paper_id)} onLoadSuccess={({ numPages }) => setPages(numPages)}
        onLoadError={(e) => setFailed(e.message)} loading={<Skeleton className="mx-auto h-[70vh] w-full" />}>
        {Array.from({ length: pages }, (_, i) => i + 1).map((n) => (
          <div key={n} ref={(el) => { pageRefs.current[n] = el; }} className="relative mx-auto mb-4 w-fit overflow-hidden rounded-lg shadow-md">
            <Page pageNumber={n} width={width} renderAnnotationLayer={false}
              loading={<Skeleton className="h-[60vh] w-full" />} />
            <PageHighlights paragraph={paragraph} page={n} />
          </div>
        ))}
      </Document>
    </div>
  );
}
