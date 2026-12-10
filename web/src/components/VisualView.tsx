import { lazy, Suspense } from "react";
import type { PaperMap, TrustCounts, VisualResult } from "@/lib/types";
import { PaperMapStrip } from "./PaperMapStrip";
import { TrustOverview } from "./TrustOverview";
import { Skeleton } from "./ui/skeleton";

const MethodFlow = lazy(() => import("./MethodFlow").then((m) => ({ default: m.MethodFlow })));
const ConceptMap = lazy(() => import("./ConceptMap").then((m) => ({ default: m.ConceptMap })));
const ResultsChart = lazy(() => import("./ResultsChart").then((m) => ({ default: m.ResultsChart })));

export function Panel({ title, source, children }: { title: string; source: string; children: React.ReactNode }) {
  return (
    <section className="card space-y-4 p-5">
      <header>
        <h2 className="text-base font-semibold">{title}</h2>
        <p className="text-xs text-muted">{source}</p>
      </header>
      <Suspense fallback={<Skeleton className="h-48" />}>{children}</Suspense>
    </section>
  );
}

/** Paper map and trust overview need no LLM; the other three come from M3's validated visual spec. */
export function VisualView({ v, map, trust, llmPanel }: { v: VisualResult | null; map: PaperMap | null; trust: TrustCounts; llmPanel?: React.ReactNode }) {
  return (
    <div className="space-y-6">
      {map && <Panel title="Paper map" source="How the paper is built: each block is a paragraph, coloured by its rhetorical role.">
        <PaperMapStrip map={map} /></Panel>}
      <Panel title="Claim trust overview" source="What happened to the generated claims of this paper so far.">
        <TrustOverview trust={trust} /></Panel>
      {llmPanel}
      {v && <>
        <Panel title="Method flow" source="Steps extracted by M3; each step's detail is a verified claim with citations.">
          <MethodFlow steps={v.method_flow} /></Panel>
        <Panel title="Results" source="Numbers extracted by M3; a value is drawn only if it occurs in the paragraph it cites.">
          <ResultsChart points={v.results_chart} /></Panel>
        <Panel title="Concept map" source="Key terms and relations extracted by M3; every edge is a verified claim.">
          <ConceptMap nodes={v.concept_nodes} edges={v.concept_edges} /></Panel>
      </>}
    </div>
  );
}
