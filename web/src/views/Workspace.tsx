import * as Tabs from "@radix-ui/react-tabs";
import { motion } from "framer-motion";
import { ArrowLeft, BookOpenText, Columns2, Download, FileJson, LayoutDashboard, ListTree, MessageCircleQuestion, RotateCw, Settings2, UserRound, Zap } from "lucide-react";
import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { AskDrawer } from "@/components/AskDrawer";
import { DeepView } from "@/components/DeepView";
import { LlmSetupPanel } from "@/components/LlmSetupPanel";
import { PaperProvider } from "@/components/PaperContext";
import { ParagraphList } from "@/components/ParagraphList";
import { PipelineStepper } from "@/components/PipelineStepper";
import { ProfilePanel } from "@/components/ProfilePanel";
import { SettingsPanel } from "@/components/SettingsPanel";
import { Splitter } from "@/components/Splitter";
import { SummaryView } from "@/components/SummaryView";
import { ThemeToggle } from "@/components/ThemeToggle";
import { VisualView } from "@/components/VisualView";
import { WithheldPanel } from "@/components/WithheldPanel";
import { Button } from "@/components/ui/button";
import { Segmented } from "@/components/ui/segmented";
import { Sheet } from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { Tooltip } from "@/components/ui/tooltip";
import { api } from "@/lib/api";
import { download, toJson, toMarkdown } from "@/lib/export";
import { navigate } from "@/lib/router";
import { levelsFor, useAppState } from "@/lib/state";
import type { Choices, ComponentsInfo, Level, LevelResult, Paper, PaperMap, TrustCounts } from "@/lib/types";
import { useExplain } from "@/lib/useExplain";

const PdfViewer = lazy(() => import("@/components/PdfViewer"));

export const LEVELS: { value: Level; label: string; icon: typeof Zap }[] = [
  { value: "summary", label: "Quick summary", icon: Zap },
  { value: "deep", label: "Deep explanation", icon: ListTree },
  { value: "visual", label: "Visual", icon: LayoutDashboard },
];

export function LevelSwitcher({ level, onChange, generator }: { level: Level; onChange: (l: Level) => void; generator: Choices["generator"] }) {
  const can = levelsFor(generator);
  return (
    <Segmented label="Explanation level" layoutId="level" value={level} onChange={(v) => onChange(v as Level)}
      segments={LEVELS.map((l) => ({ ...l, disabled: !can.includes(l.value),
        hint: can.includes(l.value) ? undefined : "Needs an LLM generator (Ollama or the fine-tuned model)" }))} />
  );
}

const sumTrust = (results: LevelResult[]): TrustCounts => results.reduce((t, r) => ({
  verified: t.verified + r.trust.verified, rewritten: t.rewritten + r.trust.rewritten,
  withheld: t.withheld + r.trust.withheld, unverified: t.unverified + r.trust.unverified,
}), { verified: 0, rewritten: 0, withheld: 0, unverified: 0 });

function Notes({ result }: { result: LevelResult }) {
  const c = result.meta.components;
  const notes = result.meta.notes ?? [];
  return (
    <div className="space-y-1 text-xs text-muted">
      {c && <p>Generator: <b className="text-fg">{c.generator}</b> · retriever {c.retriever} · verifier {c.verifier}{result.meta.cached ? " · from cache" : ""}</p>}
      {notes.map((n) => <p key={n}>Note: {n}</p>)}
    </div>
  );
}

/** One level for one set of choices: stepper while running, then the level's view and its withheld claims. */
function LevelPane({ paper, level, choices, map, info, onOpenSettings, compact, onResult }: {
  paper: Paper; level: Level; choices: Choices; map: PaperMap | null; info: ComponentsInfo | null;
  onOpenSettings: () => void; compact?: boolean; onResult?: (r: LevelResult) => void;
}) {
  const { profile } = useAppState();
  const capable = levelsFor(choices.generator).includes(level);
  const wantsRun = capable || level === "summary";
  const { run, rerun, done } = useExplain(paper.paper_id, level, choices, profile, wantsRun);
  const allDone = Object.values(done);
  useEffect(() => {
    if (run.result && onResult) onResult(run.result);
  }, [run.result, onResult]);
  const llmPanel = !capable ? <LlmSetupPanel level={level} info={info} onOpenSettings={onOpenSettings} /> : null;

  if (!capable && level !== "visual") return llmPanel;
  if (!capable && level === "visual") {
    return <VisualView v={null} map={map} trust={sumTrust(allDone)} llmPanel={llmPanel} />;
  }
  const r = run.result;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <PipelineStepper status={run.status} details={run.details} />
        {!run.running && r && (
          <Tooltip content="Generate this level again, ignoring the cache">
            <Button variant="ghost" size="sm" onClick={rerun}><RotateCw className="h-3.5 w-3.5" aria-hidden />Regenerate</Button>
          </Tooltip>
        )}
      </div>
      {run.error && (
        <div role="alert" className="card border-bad/40 p-4 text-sm">
          <p className="font-medium text-bad">This level could not be generated.</p>
          <p className="mt-1 text-muted">{run.error}</p>
        </div>
      )}
      {run.running && !r && (
        <div className="space-y-3" aria-busy="true" aria-label="Generating">
          <Skeleton className="h-24" /><Skeleton className="h-16" /><Skeleton className="h-16" /><Skeleton className="h-16" />
        </div>
      )}
      {r && (
        <motion.div key={`${level}-${compact}`} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2 }} className="space-y-5">
          {r.summary && <SummaryView s={r.summary} />}
          {r.deep && <DeepView d={r.deep} />}
          {level === "visual" && <VisualView v={r.visual} map={map} trust={sumTrust(allDone)} />}
          <WithheldPanel claims={r.withheld} />
          <Notes result={r} />
        </motion.div>
      )}
    </div>
  );
}

function PaperPanel({ paper }: { paper: Paper }) {
  const [tab, setTab] = useState(paper.has_pdf ? "pdf" : "text");
  return (
    <Tabs.Root value={tab} onValueChange={setTab} className="flex h-full flex-col">
      <Tabs.List aria-label="Paper view" className="flex gap-1 border-b border-border px-4 py-2">
        {paper.has_pdf && <Tabs.Trigger value="pdf" className="rounded-md px-3 py-1 text-sm text-muted data-[state=active]:bg-surface-2 data-[state=active]:text-fg">PDF</Tabs.Trigger>}
        <Tabs.Trigger value="text" className="rounded-md px-3 py-1 text-sm text-muted data-[state=active]:bg-surface-2 data-[state=active]:text-fg">Paragraphs</Tabs.Trigger>
      </Tabs.List>
      {paper.has_pdf && (
        <Tabs.Content value="pdf" className="min-h-0 flex-1" forceMount hidden={tab !== "pdf"}>
          <Suspense fallback={<Skeleton className="m-5 h-[70vh]" />}><PdfViewer /></Suspense>
        </Tabs.Content>
      )}
      <Tabs.Content value="text" className="min-h-0 flex-1 overflow-y-auto"><ParagraphList /></Tabs.Content>
    </Tabs.Root>
  );
}

function useMediaQuery(q: string) {
  const [m, setM] = useState(() => window.matchMedia(q).matches);
  useEffect(() => {
    const mq = window.matchMedia(q);
    const on = () => setM(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [q]);
  return m;
}

export function Workspace({ paperId }: { paperId: string }) {
  const { info, choices, setChoices, profile, setProfile, applyPreset } = useAppState();
  const [paper, setPaper] = useState<Paper | null>(null);
  const [map, setMap] = useState<PaperMap | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [level, setLevel] = useState<Level>("summary");
  const [drawer, setDrawer] = useState<null | "settings" | "profile" | "ask">(null);
  const [compare, setCompare] = useState(false);
  const [right, setRight] = useState<Choices | null>(null);
  const [latest, setLatest] = useState<Partial<Record<Level, LevelResult>>>({});
  const keep = useCallback((r: LevelResult) => setLatest((x) => (x[r.level] === r ? x : { ...x, [r.level]: r })), []);
  const wide = useMediaQuery("(min-width: 1024px)");

  useEffect(() => {
    api.paper(paperId).then(setPaper).catch((e) => setError((e as Error).message));
    api.map(paperId).then(setMap).catch(() => setMap(null));
  }, [paperId]);

  const compareChoices = useMemo<Choices>(() => right ?? info?.presets.find((p) => p.key === "compare")?.compare_with
    ?? { ...choices, retriever: "bm25", role_prior: false, verifier: "lexical" }, [right, info, choices]);

  if (error) {
    return (
      <main className="mx-auto max-w-lg space-y-4 p-10 text-center">
        <p className="text-lg font-medium">This paper is not loaded on the server anymore.</p>
        <p className="text-sm text-muted">{error}</p>
        <Button variant="primary" onClick={() => navigate("/")}>Upload a paper</Button>
      </main>
    );
  }
  if (!paper) return <div className="space-y-4 p-8"><Skeleton className="h-10 w-1/2" /><Skeleton className="h-64" /></div>;

  const exportAll = (fmt: "md" | "json") => {
    if (!Object.keys(latest).length) return;
    const results = latest;
    const base = (paper.title || paper.filename).replace(/[^\w-]+/g, "_").slice(0, 60);
    if (fmt === "md") download(`${base}.md`, toMarkdown(paper, results), "text/markdown");
    else download(`${base}.json`, toJson(paper, results), "application/json");
  };

  const openSettings = () => setDrawer("settings");
  const left = compare ? (
    <div className="grid gap-4 p-5 xl:grid-cols-2">
      {[{ title: "A · current settings", c: choices, set: setChoices }, { title: "B · comparison", c: compareChoices, set: setRight }].map((col, i) => (
        <section key={i} className="min-w-0 space-y-4" aria-label={col.title}>
          <details className="card p-4">
            <summary className="cursor-pointer text-sm font-semibold">{col.title}: {col.c.generator} · {col.c.retriever}{col.c.role_prior ? "+prior" : ""} · {col.c.verifier}</summary>
            {info && <div className="mt-4"><SettingsPanel info={info} choices={col.c} onChange={(c) => col.set(c)} idPrefix={`cmp${i}`} /></div>}
          </details>
          <LevelPane paper={paper} level={level} choices={col.c} map={map} info={info} onOpenSettings={openSettings} compact
            onResult={i === 0 ? keep : undefined} />
        </section>
      ))}
    </div>
  ) : (
    <div className="mx-auto max-w-3xl p-6">
      <LevelPane paper={paper} level={level} choices={choices} map={map} info={info} onOpenSettings={openSettings} onResult={keep} />
    </div>
  );

  return (
    <PaperProvider paper={paper}>
      <div className="flex h-full flex-col">
        <header className="flex flex-wrap items-center gap-3 border-b border-border bg-surface/80 px-4 py-3 backdrop-blur">
          <Button variant="ghost" size="icon" onClick={() => navigate("/")} aria-label="Back to upload"><ArrowLeft className="h-4 w-4" aria-hidden /></Button>
          <div className="min-w-0 flex-1">
            <h1 className="truncate text-sm font-semibold" title={paper.title}>{paper.title || paper.filename}</h1>
            <p className="truncate text-xs text-muted">{paper.authors || `${paper.n_paragraphs} paragraphs`}</p>
          </div>
          <LevelSwitcher level={level} onChange={setLevel} generator={choices.generator} />
          <div className="flex items-center gap-1">
            <Tooltip content="Compare two settings side by side"><Button variant={compare ? "primary" : "ghost"} size="icon" aria-pressed={compare} aria-label="Compare mode" onClick={() => setCompare((c) => !c)}><Columns2 className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Ask the paper"><Button variant="ghost" size="icon" aria-label="Ask the paper" onClick={() => setDrawer("ask")}><MessageCircleQuestion className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Reader profile"><Button variant="ghost" size="icon" aria-label="Reader profile" onClick={() => setDrawer("profile")}><UserRound className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Settings"><Button variant="ghost" size="icon" aria-label="Settings" onClick={openSettings}><Settings2 className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Export as Markdown"><Button variant="ghost" size="icon" aria-label="Export as Markdown" onClick={() => exportAll("md")}><Download className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Export as JSON"><Button variant="ghost" size="icon" aria-label="Export as JSON" onClick={() => exportAll("json")}><FileJson className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <Tooltip content="Evaluation dashboard"><Button variant="ghost" size="icon" aria-label="Evaluation dashboard" onClick={() => navigate("/evaluation")}><BookOpenText className="h-4 w-4" aria-hidden /></Button></Tooltip>
            <ThemeToggle />
          </div>
        </header>
        {paper.notes.map((n) => <p key={n} className="border-b border-border bg-warn/10 px-4 py-1.5 text-xs">{n}</p>)}
        <div className="min-h-0 flex-1">
          {wide ? <Splitter left={left} right={<PaperPanel paper={paper} />} initial={compare ? 0.64 : 0.55} /> : (
            <Tabs.Root defaultValue="explain" className="flex h-full flex-col">
              <Tabs.List className="flex gap-1 border-b border-border px-4 py-2" aria-label="Workspace">
                <Tabs.Trigger value="explain" className="rounded-md px-3 py-1 text-sm data-[state=active]:bg-surface-2">Explanation</Tabs.Trigger>
                <Tabs.Trigger value="paper" className="rounded-md px-3 py-1 text-sm data-[state=active]:bg-surface-2">Paper</Tabs.Trigger>
              </Tabs.List>
              <Tabs.Content value="explain" className="min-h-0 flex-1 overflow-y-auto">{left}</Tabs.Content>
              <Tabs.Content value="paper" className="min-h-0 flex-1" forceMount>{<PaperPanel paper={paper} />}</Tabs.Content>
            </Tabs.Root>
          )}
        </div>
      </div>
      <Sheet open={drawer === "settings"} onOpenChange={(o) => setDrawer(o ? "settings" : null)} title="Settings" description="Choose the model behind each step.">
        {info ? <SettingsPanel info={info} choices={choices} onChange={setChoices} onPreset={(k) => { const cw = applyPreset(k); if (cw) { setRight(cw); setCompare(true); } }} />
          : <Skeleton className="h-64" />}
      </Sheet>
      <Sheet open={drawer === "profile"} onOpenChange={(o) => setDrawer(o ? "profile" : null)} title="Reader profile" description="Explanations are written for this reader.">
        <ProfilePanel profile={profile} onChange={setProfile} />
      </Sheet>
      <AskDrawer open={drawer === "ask"} onOpenChange={(o) => setDrawer(o ? "ask" : null)} paperId={paper.paper_id} choices={choices} />
    </PaperProvider>
  );
}
