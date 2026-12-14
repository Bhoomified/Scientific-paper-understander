import { AlertTriangle, CheckCircle2, Clock, Cpu, ExternalLink, FileText, Layers, Sigma } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { ExpandableExplainer, fmt, MetricCard, Pill, pm, ReviewSection, SourceNote } from "@/components/review/primitives";
import { ReviewLayout, type ReviewNavItem } from "@/components/review/ReviewLayout";
import { RoleLegend } from "@/components/RoleTag";
import { Segmented } from "@/components/ui/segmented";
import { Skeleton } from "@/components/ui/skeleton";
import { api } from "@/lib/api";
import { ROLE_META, ROLES } from "@/lib/roles";
import type { M1Review, Role } from "@/lib/types";
import { ArchitectureFlow, m1Blocks, totalParams } from "./review/ArchitectureFlow";
import { ClassShareChart, LossCurveChart, MethodMetricChart, PerClassChart } from "./review/charts";
import { ConfusionMatrix } from "./review/ConfusionMatrix";
import { LiveDemo } from "./review/LiveDemo";
import { ExampleAbstract, OurBaselinesTable, PipelineGlyph, PublishedTable } from "./review/sections";

export const M1_NAV: ReviewNavItem[] = [
  { id: "problem", label: "Problem" },
  { id: "paper", label: "CSAbstruct paper" },
  { id: "dataset", label: "Dataset" },
  { id: "model", label: "Model" },
  { id: "training", label: "Training" },
  { id: "sota", label: "Baselines & SOTA" },
  { id: "results", label: "Results & analysis" },
];

const range = (xs: (number | null)[]) => {
  const v = xs.filter((x): x is number => x !== null);
  return v.length ? [Math.min(...v), Math.max(...v)] as const : null;
};
const int = (n: number | null | undefined) => (n === null || n === undefined ? null : n.toLocaleString("en-US"));
const pct = (n: number | null | undefined, d = 1) => (n === null || n === undefined ? null : `${(n * 100).toFixed(d)}%`);
const signed = (n: number | null | undefined) => (n === null || n === undefined ? "Not available" : `${n >= 0 ? "+" : "−"}${Math.abs(n).toFixed(3)}`);

export function ReviewM1() {
  const [data, setData] = useState<M1Review | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.reviewM1().then(setData).catch((e) => setError(e instanceof Error ? e.message : String(e))); }, []);
  return (
    <ReviewLayout model="m1" title="M1 · Role Classifier" nav={M1_NAV}
      subtitle={<>Labels every sentence of a paper as background, objective, method, result or other. This page shows the problem, the CSAbstruct data, the model as implemented, how it was trained and how it compares, using only numbers from <code>results/</code> and <code>configs/</code>.</>}
      badges={<><Pill tone="accent"><Cpu className="h-3 w-3" aria-hidden />tiny CPU models, trained from scratch</Pill><Pill>{data?.phase2 ? "Phase 2 SciBERT: recorded results" : "Phase 2 SciBERT: pending training"}</Pill><RoleLegend /></>}>
      {!data && !error && <div className="space-y-4" aria-busy="true"><Skeleton className="h-40" /><Skeleton className="h-72" /><Skeleton className="h-72" /></div>}
      {error && (
        <div role="alert" className="card flex items-start gap-3 p-5">
          <AlertTriangle className="h-5 w-5 text-warn" aria-hidden />
          <div><p className="font-medium">Could not load the M1 review data.</p><p className="text-sm text-muted">{error}. Is the API running (<code>make app</code>)?</p></div>
        </div>
      )}
      {data && <><Phase2Evidence r={data} /><ReviewBody r={data} /></>}
    </ReviewLayout>
  );
}

function ReviewBody({ r }: { r: M1Review }) {
  const row = (m: string) => r.summary.find((s) => s.model === m);
  const ctx = row("tiny_context");
  const a = r.analysis;
  const train = r.splits.find((s) => s.split === "train");
  const showcase = pickShowcase(r);

  return (
    <>
      {r.missing.length > 0 && (
        <div role="status" className="card flex items-start gap-3 border-warn/50 p-4 text-sm">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-warn" aria-hidden />
          <div><p className="font-medium">Some result files are missing, so parts of this page show “Not available”.</p>
            <p className="text-muted">Missing: {r.missing.join(", ")}. Run <code>make train-tiny experiments-tiny</code> to produce them.</p></div>
        </div>
      )}

      <ReviewSection id="problem" index={1} title="Problem understanding"
        lead="A research paper mixes background, goals, methods and findings. M1 tells them apart one sentence at a time, so the rest of PaperTrace knows where to look.">
        <div className="grid gap-4 md:grid-cols-3">
          <Feature icon={FileText} title="Input">One sentence, read together with the other sentences of the same abstract or paragraph.</Feature>
          <Feature icon={Layers} title="Output">A probability for each of the five roles; the paragraph role is the average over its sentences.</Feature>
          <Feature icon={Sigma} title="Used by">The paper map colours paragraphs by role, and M2's retriever adds a role prior: a “method” question prefers METHOD paragraphs.</Feature>
        </div>
        {showcase ? <PipelineGlyph sentence={showcase.s} role={showcase.role} /> : <p className="text-sm text-muted">Not available: CSAbstruct test data is not downloaded (<code>make data</code>).</p>}
        <LiveDemo examples={r.examples} checkpointAvailable={r.checkpoint_available} />
      </ReviewSection>

      <ReviewSection id="paper" index={2} title="Contributions of the CSAbstruct paper"
        lead={<><a href={r.dataset.paper_url} target="_blank" rel="noreferrer" className="font-medium text-fg underline decoration-border underline-offset-2 hover:text-accent">{r.dataset.paper}<ExternalLink className="ml-1 inline h-3 w-3 align-baseline" aria-hidden /></a>, arXiv:1909.04054. Summarised in our own words from the paper.</>}>
        <ol className="grid gap-4 md:grid-cols-3">
          {r.contributions.map((c, i) => (
            <li key={i} className="card space-y-2 p-5">
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-accent-soft text-sm font-semibold">{i + 1}</span>
              <p className="text-sm leading-relaxed">{c}</p>
            </li>
          ))}
        </ol>
        <ExpandableExplainer title="Why does a CS-abstract dataset matter for understanding papers?">
          Earlier sentence-role datasets were mostly biomedical (PubMed-RCT), where abstracts often come with headings like “Methods”. Computer-science abstracts have no headings, so a model has to infer the role from wording and position. That is the situation PaperTrace faces with every CS paper it reads.
        </ExpandableExplainer>
        <SourceNote>Cohan et al. (2019), sections 1, 3 and 4, read from arXiv:1909.04054v2.</SourceNote>
      </ReviewSection>

      <ReviewSection id="dataset" index={3} title="Dataset details"
        lead={<>CSAbstruct: {int(r.dataset.n_abstracts_reported)} computer-science abstracts with one label per sentence, five labels ({r.dataset.labels.join(", ")}).</>}>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {r.splits.map((s) => (
            <MetricCard key={s.split} label={`${s.split} split`} testId={`split-${s.split}`}
              value={s.abstracts === null ? null : `${int(s.abstracts)} abstracts`}
              hint={<>{int(s.sentences)} sentences · {fmt(s.sentences_per_abstract, 1)} per abstract{s.official_abstracts !== null && s.official_abstracts !== s.abstracts ? <><br />official file: {int(s.official_abstracts)} abstracts; we drop {int((s.official_abstracts ?? 0) - (s.abstracts ?? 0))} that overlap other datasets' test papers</> : null}</>} />
          ))}
          <MetricCard label="Total (official files)" value={(() => { const t = r.splits.reduce((acc, s) => acc + (s.official_abstracts ?? 0), 0); return t ? `${int(t)} abstracts` : null; })()}
            hint={`Paper reports ${int(r.dataset.n_abstracts_reported)}.`} />
        </div>
        {r.splits.length > 0 && <div className="card p-5"><ClassShareChart splits={r.splits} /></div>}
        <ExpandableExplainer title="How was it built?">{r.dataset.construction}</ExpandableExplainer>
        {r.examples.length > 0
          ? <div className="grid gap-4 lg:grid-cols-2">{r.examples.slice(0, 2).map((ex, i) => <ExampleAbstract key={ex.abstract_id} ex={ex} index={i} />)}</div>
          : <p className="text-sm text-muted">Example abstracts not shown: <code>data/raw/csabstruct/</code> is not downloaded (<code>make data</code>).</p>}
        <div className="card space-y-1 p-4 text-sm"><p className="font-medium">Licence</p><p className="text-muted">{r.dataset.licence}</p></div>
        <SourceNote>results/data_stats.csv (after leakage exclusion), the official jsonl files, and Cohan et al. (2019) section 3.</SourceNote>
      </ReviewSection>

      <ModelSection r={r} />
      <TrainingSection r={r} trainShares={train?.shares ?? null} />

      <ReviewSection id="sota" index={6} title="Baselines and published state of the art"
        lead="Our numbers and published numbers are in separate tables. Our baselines are not state of the art; they show what each part of M1 adds.">
        <div className="card p-5"><OurBaselinesTable review={r} /></div>
        <div className="card p-5"><PublishedTable rows={r.published} ourMicro={ctx?.metrics.micro_f1?.mean ?? null} /></div>
        <div className="grid gap-4 md:grid-cols-2">
          <div className="card space-y-1 p-4 text-sm">
            <p className="font-medium">Fair comparison</p>
            <p className="text-muted">Published CSAbstruct results are micro-F1, so we compare our micro-F1 ({pct(ctx?.metrics.micro_f1?.mean) ?? "Not available"}) with theirs. Gap to the best comparable published score: <b className="text-fg">{a.gap_to_published_micro === null ? "Not available" : `${a.gap_to_published_micro.toFixed(1)} points`}</b>.</p>
          </div>
          <div className="card space-y-1 p-4 text-sm">
            <p className="font-medium">Why a gap is expected</p>
            <p className="text-muted">Our model has about {int(r.model_stats.find((m) => m.variant === "tiny_context")?.params)} parameters and learns its word vectors from 11k sentences on a CPU. The published models start from SciBERT, pretrained on millions of scientific papers. Phase 2 results, when available, are displayed separately above.</p>
          </div>
        </div>
        <SourceNote>Table A: results/m1_roles_summary.csv. Table B: Cohan et al. (2019) Table 3; Lan et al. (2024) Table 2. Other published CSAbstruct results: to verify.</SourceNote>
      </ReviewSection>

      <ResultsSection r={r} />
    </>
  );
}

/** Where dev loss bottoms out versus where dev macro-F1 peaks, per seed, read from the curve files. */
function CurveNote({ curves }: { curves: M1Review["curves"] }) {
  const per = curves.map((c) => {
    const pts = c.points.filter((p) => p.dev_loss !== null && p.dev_macro_f1 !== null);
    if (!pts.length) return null;
    const minLoss = pts.reduce((a, b) => ((b.dev_loss as number) < (a.dev_loss as number) ? b : a));
    const bestF1 = pts.reduce((a, b) => ((b.dev_macro_f1 as number) > (a.dev_macro_f1 as number) ? b : a));
    return { seed: c.seed, minLoss: minLoss.epoch, bestF1: bestF1.epoch };
  }).filter((x): x is { seed: number; minLoss: number; bestF1: number } => !!x);
  return (
    <div className="space-y-1 text-xs text-muted">
      {per.length > 0 && (
        <p>Lowest dev loss vs best dev macro-F1 (the early-stopping metric): {per.map((p) => `seed ${p.seed}: epoch ${p.minLoss} vs ${p.bestF1}`).join("; ")}.
          {per.some((p) => p.bestF1 > p.minLoss) && " Macro-F1 can keep improving after the loss turns up (a common reason: more sentences become correct while the remaining mistakes become more confident); early stopping follows macro-F1, not the loss."}</p>
      )}
      <p>Seeds stop at different epochs, so later points of the mean line average fewer seeds; hover a point to see how many.</p>
    </div>
  );
}

/** A real test sentence with its gold label, preferring an OBJECTIVE sentence (the role M1 finds hardest). */
function pickShowcase(r: M1Review): { s: string; role: Role } | null {
  for (const ex of r.examples) {
    const i = ex.labels.indexOf("objective");
    if (i >= 0) return { s: ex.sentences[i], role: ex.labels[i] };
  }
  const ex = r.examples[0];
  return ex ? { s: ex.sentences[0], role: ex.labels[0] } : null;
}

function Feature({ icon: Icon, title, children }: { icon: typeof FileText; title: string; children: React.ReactNode }) {
  return (
    <div className="card space-y-2 p-5">
      <Icon className="h-5 w-5 text-accent" aria-hidden />
      <p className="font-medium">{title}</p>
      <p className="text-sm leading-relaxed text-muted">{children}</p>
    </div>
  );
}

function ModelSection({ r }: { r: M1Review }) {
  const [variant, setVariant] = useState<"with" | "without">("with");
  const blocksWith = m1Blocks(r.config_tiny, r.vocab_size, true);
  const blocksWithout = m1Blocks(r.config_tiny, r.vocab_size, false);
  const csv = (v: string) => r.model_stats.find((m) => m.variant === v)?.params ?? null;
  const computedWith = totalParams(blocksWith), computedWithout = totalParams(blocksWithout);
  const macro = (m: string) => r.summary.find((s) => s.model === m)?.metrics.macro_f1;
  return (
    <ReviewSection id="model" index={4} title="Model details"
      lead="Drawn from src/papertrace/roles/model.py: a word-level sentence encoder, then a second BiLSTM that reads the sentences of the abstract in order.">
      <Segmented label="Architecture variant" layoutId="arch-variant" value={variant} onChange={(v) => setVariant(v as typeof variant)}
        segments={[{ value: "with", label: "With context BiLSTM" }, { value: "without", label: "Without context BiLSTM" }]} />
      <ArchitectureFlow key={variant} blocks={variant === "with" ? blocksWith : blocksWithout} />
      <div className="grid gap-4 md:grid-cols-2" data-testid="context-compare">
        {([["with", "tiny_context", blocksWith, computedWith], ["without", "tiny_no_context", blocksWithout, computedWithout]] as const).map(([k, v, , computed]) => (
          <div key={k} className={`card space-y-3 p-5 ${k === "with" ? "ring-1 ring-accent/50" : ""}`}>
            <p className="font-medium">{k === "with" ? "With context BiLSTM" : "Without context BiLSTM"}</p>
            <p className="text-sm text-muted">{k === "with" ? "Each sentence vector is re-read with its neighbours before classification." : "Each sentence is classified on its own words only."}</p>
            <dl className="grid grid-cols-2 gap-3 text-sm">
              <div><dt className="text-xs text-muted">Parameters</dt><dd className="text-lg font-semibold tabular-nums">{int(csv(v)) ?? "Not available"}</dd>
                <dd className="text-[11px] text-muted">{computed !== null && csv(v) !== null ? (computed === csv(v) ? <span className="text-good"><CheckCircle2 className="mr-0.5 inline h-3 w-3" aria-hidden />matches the per-block sum</span> : <span className="text-warn">per-block sum {int(computed)}</span>) : null}</dd></div>
              <div><dt className="text-xs text-muted">Macro-F1 (test)</dt><dd className="text-lg font-semibold tabular-nums">{pm(macro(v)?.mean, macro(v)?.std) ?? "Not available"}</dd></div>
            </dl>
          </div>
        ))}
      </div>
      <SourceNote>Parameters: results/m1_model_stats.csv; per-block counts computed from configs/m1_tiny.yaml and the checkpoint vocabulary ({int(r.vocab_size) ?? "not available"} words); Macro-F1: results/m1_roles_summary.csv.</SourceNote>
    </ReviewSection>
  );
}

const STEPS = [
  ["Tokenise", "Lower-case, split each sentence into words, cut at the configured length."],
  ["Build vocabulary", "Words seen at least twice in the training split; others become [UNK]."],
  ["Batch abstracts", "Batches of whole abstracts, so the context BiLSTM sees sentences in order."],
  ["Forward", "Embedding → sentence BiLSTM → mean pool → context BiLSTM → linear."],
  ["Weighted loss", "Cross-entropy with a larger weight on rare roles."],
  ["AdamW + warm-up", "Linear warm-up, then linear decay; gradient clipping."],
  ["Early stopping", "Keep the epoch with the best dev macro-F1; stop after no gain for `patience` epochs."],
] as const;

function TrainingSection({ r, trainShares }: { r: M1Review; trainShares: Record<Role, number | null> | null }) {
  const t = r.config_tiny.train ?? {};
  const full = r.config_full;
  const weights = useMemo(() => {
    if (!trainShares || ROLES.some((x) => !trainShares[x])) return null;
    const raw = ROLES.map((x) => 1 / Math.sqrt(trainShares[x] as number));
    const mean = raw.reduce((a, b) => a + b, 0) / raw.length;
    return Object.fromEntries(ROLES.map((x, i) => [x, raw[i] / mean])) as Record<Role, number>;
  }, [trainShares]);
  const times = (v: string) => range(r.model_stats.filter((m) => m.variant === v).map((m) => m.train_time_s));
  const epochs = (v: string) => range(r.runs.filter((m) => m.model === v).map((m) => m.epochs));
  const hp: [string, unknown][] = [["Epochs (max)", t.epochs], ["Batch size (abstracts)", t.batch_size], ["Learning rate (encoder)", t.lr_encoder], ["Learning rate (head)", t.lr_head],
    ["Weight decay", t.weight_decay], ["Warm-up ratio", t.warmup_ratio], ["Early-stopping patience", t.patience], ["Gradient clip", t.grad_clip],
    ["Dropout", r.config_tiny.model?.dropout], ["Seeds", "0, 1, 2"]];
  return (
    <ReviewSection id="training" index={5} title="Training details"
      lead="CSAbstruct official splits; we tune only on dev and touch the test split once per run.">
      <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7" aria-label="Training process">
        {STEPS.map(([title, text], i) => (
          <li key={title} className="card relative space-y-1 p-3">
            <span className="text-[11px] font-semibold text-accent">Step {i + 1}</span>
            <p className="text-sm font-medium">{title}</p>
            <p className="text-xs leading-relaxed text-muted">{text}</p>
          </li>
        ))}
      </ol>
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="card space-y-3 p-5">
          <p className="font-medium">Loss: weighted cross-entropy</p>
          <p className="font-mono text-sm leading-7">L = −Σ w<sub>y</sub> log p(y | sentence) / Σ w<sub>y</sub><br />w<sub>c</sub> ∝ 1/√freq(c)</p>
          {weights && (
            <ul className="space-y-1.5" aria-label="Class weights">
              {ROLES.map((x) => (
                <li key={x} className="grid grid-cols-[6.5rem_minmax(0,1fr)_7rem] items-center gap-2 text-xs">
                  <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: ROLE_META[x].color }} aria-hidden />{ROLE_META[x].label}</span>
                  <span className="h-2 overflow-hidden rounded-full bg-surface-2"><span className="block h-full rounded-full" style={{ width: `${(weights[x] / Math.max(...Object.values(weights))) * 100}%`, background: ROLE_META[x].color }} /></span>
                  <span className="tabular-nums text-muted">w = {weights[x].toFixed(2)} · {pct(trainShares?.[x])}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="text-[11px] text-muted">Weights computed here from the training-split shares, the same rule as train.py (normalised to mean 1).</p>
          <ExpandableExplainer title="Why give rare classes more weight?">
            OTHER is about 3% of training sentences and OBJECTIVE about 12%. With a plain loss the model can ignore them and still look accurate. Weighting by 1/√frequency raises their share of the gradient without the instability of full inverse-frequency weights. Macro-F1, our early-stopping metric, rewards every role equally.
          </ExpandableExplainer>
        </div>
        <div className="card space-y-3 p-5">
          <p className="font-medium">Hyperparameters (configs/m1_tiny.yaml)</p>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-sm">
            {hp.map(([k, v]) => <div key={k} className="contents"><dt className="text-muted">{k}</dt><dd className="tabular-nums">{v === undefined ? "Not available" : String(v)}</dd></div>)}
          </dl>
          <div className="grid grid-cols-2 gap-3 pt-2">
            {(["tiny_context", "tiny_no_context"] as const).map((v) => {
              const tr = times(v), ep = epochs(v);
              return (
                <div key={v} className="rounded-lg bg-surface-2/60 p-3 text-xs">
                  <p className="font-medium">{v === "tiny_context" ? "With context" : "Without context"}</p>
                  <p className="mt-1 flex items-center gap-1 text-muted"><Clock className="h-3 w-3" aria-hidden />{tr ? `${tr[0].toFixed(0)}–${tr[1].toFixed(0)} s per run on CPU` : "Not available"}</p>
                  <p className="text-muted">{ep ? `${ep[0]}–${ep[1]} epochs (early stopping)` : "Epochs not available"}</p>
                </div>
              );
            })}
          </div>
        </div>
      </div>
      <div className="card space-y-3 border-dashed p-5" data-testid="planned-scibert">
        <div className="flex flex-wrap items-center gap-2"><p className="font-medium">Original full-mode proposal (Phase 1 reference)</p><Pill>historical configuration</Pill></div>
        <p className="text-sm text-muted">Same classifier with the word encoder replaced by <code>{String(full.model?.pretrained ?? "Not available")}</code>. Needs a GPU (Colab).</p>
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-4">
          {([["Epochs", full.train?.epochs], ["Batch", full.train?.batch_size], ["LR encoder", full.train?.lr_encoder], ["LR head", full.train?.lr_head], ["Max tokens", full.model?.max_sentence_tokens]] as const).map(([k, v]) => (
            <div key={k}><dt className="text-xs text-muted">{k}</dt><dd className="tabular-nums">{v === undefined ? "Not available" : String(v)}</dd></div>
          ))}
        </dl>
        <pre className="overflow-x-auto rounded-lg bg-surface-2 p-3 text-xs"><code>{r.full_mode_command}</code></pre>
      </div>
      <SourceNote>configs/m1_tiny.yaml, configs/m1_full.yaml, results/m1_model_stats.csv, results/m1_roles_runs.csv.</SourceNote>
    </ReviewSection>
  );
}

function ResultsSection({ r }: { r: M1Review }) {
  const a = r.analysis;
  const [variant, setVariant] = useState("tiny_context");
  const [seed, setSeed] = useState<string>("mean");
  const curves = r.curves.filter((c) => c.variant === variant);
  const seeds = [...new Set(curves.map((c) => c.seed))].sort();
  const row = (m: string) => r.summary.find((s) => s.model === m);
  const biggest = [...a.class_gains].filter((g) => g.gain !== null).sort((x, y) => (y.gain ?? 0) - (x.gain ?? 0));
  const smallest = biggest[biggest.length - 1];
  return (
    <ReviewSection id="results" index={7} title="Results and analysis"
      lead="Test-split scores of all four methods, mean and standard deviation over seeds 0, 1 and 2.">
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Best macro-F1 (ours)" emphasis value={pm(row(a.best_model ?? "")?.metrics.macro_f1?.mean, row(a.best_model ?? "")?.metrics.macro_f1?.std)} hint={row(a.best_model ?? "")?.label} testId="metric-best" />
        <MetricCard label="Micro-F1, same model" value={pm(row(a.best_model ?? "")?.metrics.micro_f1?.mean, row(a.best_model ?? "")?.metrics.micro_f1?.std)} hint="the metric papers report" />
        <MetricCard label="Gain from context (macro-F1)" value={a.macro_gain_from_context === null ? null : signed(a.macro_gain_from_context)} hint={`micro-F1 ${signed(a.micro_gain_from_context)}`} />
        <MetricCard label="Hardest role" value={a.hardest_class ? ROLE_META[a.hardest_class].label : null} hint={a.hardest_class_f1 === null ? undefined : `F1 ${a.hardest_class_f1.toFixed(3)} (lowest of the five)`} />
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <div className="card p-5"><MethodMetricChart rows={r.summary} metric="macro_f1" label="Macro-F1" best={a.best_model} /></div>
        <div className="card p-5"><MethodMetricChart rows={r.summary} metric="micro_f1" label="Micro-F1" best={a.best_model} /></div>
      </div>
      <div className="card p-5"><PerClassChart withCtx={row("tiny_context")} withoutCtx={row("tiny_no_context")} /></div>
      <div className="card space-y-3 p-5">
        <p className="font-medium">Confusion matrix</p>
        <ConfusionMatrix confusion={r.confusion} seed={r.confusion_seed} />
      </div>
      <div className="card space-y-4 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="font-medium">Training and validation loss</p>
          <div className="flex flex-wrap gap-2">
            <Segmented label="Curve variant" layoutId="curve-variant" value={variant} onChange={setVariant}
              segments={[{ value: "tiny_context", label: "With context" }, { value: "tiny_no_context", label: "Without" }]} />
            <Segmented label="Seed" layoutId="curve-seed" value={seed} onChange={setSeed}
              segments={[{ value: "mean", label: "Mean" }, ...seeds.map((s) => ({ value: String(s), label: `Seed ${s}` }))]} />
          </div>
        </div>
        {curves.length ? <LossCurveChart curves={curves} seed={seed === "mean" ? "mean" : Number(seed)} /> : <p className="text-sm text-muted">Not available: no curves in results/curves/.</p>}
        <CurveNote curves={curves} />
      </div>
      <div className="grid gap-4 lg:grid-cols-3" data-testid="analysis">
        <div className="card space-y-2 p-5">
          <p className="font-medium">Why context helps</p>
          <p className="text-sm leading-relaxed text-muted">
            Adding the context BiLSTM raises macro-F1 by <b>{signed(a.macro_gain_from_context)}</b>. The largest per-role gains are {biggest.slice(0, 3).map((g, i) => <span key={g.role}>{i ? ", " : ""}<b>{ROLE_META[g.role].label}</b> ({signed(g.gain)})</span>)}
            {smallest ? <>; <b>{ROLE_META[smallest.role].label}</b> barely changes ({signed(smallest.gain)})</> : null}. Roles follow a typical order in an abstract, and the neighbouring sentences tell the model where in that order a sentence sits.
          </p>
        </div>
        <div className="card space-y-2 p-5">
          <p className="font-medium">Hardest role: {a.hardest_class ? ROLE_META[a.hardest_class].label : "Not available"}</p>
          <p className="text-sm leading-relaxed text-muted">
            F1 {fmt(a.hardest_class_f1) ?? "not available"}, the lowest of the five. In the seed-{r.confusion_seed ?? "?"} confusion matrix its sentences are most often predicted as{" "}
            {a.hardest_class_confusions.map((c, i) => <span key={c.predicted}>{i ? ", " : ""}<b>{ROLE_META[c.predicted].label}</b> ({c.count}, {pct(c.share)})</span>)}.
            Objective sentences (“we propose…”) often also describe the method or motivate the work, and context barely helps them.
          </p>
        </div>
        <div className="card space-y-2 p-5">
          <p className="font-medium">Limitations</p>
          <ul className="list-disc space-y-1 pl-4 text-sm leading-relaxed text-muted">
            <li>Tiny model trained from scratch on a CPU; no pretrained language knowledge.</li>
            <li>CSAbstruct covers abstracts only; PaperTrace applies M1 to full-paper paragraphs, which we have not evaluated.</li>
            <li>Confusion matrices and error examples are from one seed.</li>
            <li>The tiny results below do not establish SciBERT performance; consult the separate Phase 2 results.</li>
          </ul>
        </div>
      </div>
      {r.errors.length > 0 && (
        <ExpandableExplainer title={`Real errors of the trained model (${r.errors.length} from the test split, seed ${r.confusion_seed ?? "?"})`}>
          <ul className="mt-2 space-y-2">
            {r.errors.slice(0, 8).map((e, i) => (
              <li key={i} className="rounded-lg border border-border p-3">
                <p className="text-fg">{e.sentence}</p>
                <p className="mt-1 text-xs">gold <b style={{ color: ROLE_META[e.gold].color }}>{ROLE_META[e.gold].label}</b> · predicted <b style={{ color: ROLE_META[e.pred].color }}>{ROLE_META[e.pred].label}</b> ({pct(e.confidence)}) · sentence {e.position + 1} of {e.n_sentences}</p>
              </li>
            ))}
          </ul>
        </ExpandableExplainer>
      )}
      <SourceNote>results/m1_roles_summary.csv, results/m1_confusion_tiny_*.json, results/curves/m1_tiny_*.csv, results/errors/m1_errors.jsonl. Observations are computed from these files by the API.</SourceNote>
    </ReviewSection>
  );
}

function Phase2Evidence({ r }: { r: M1Review }) {
  const p = r.phase2;
  return <section className="card space-y-4 p-5" aria-label="Phase 2 training evidence">
    <h2 className="text-xl font-semibold">Phase 2 · SciBERT fine-tuning</h2>
    <p className="text-sm text-muted">Scientific WordPiece tokens → SciBERT (768-D token states) → masked mean pooling → context BiLSTM (128 per direction) → five logits. Full encoder weights are updated with weighted cross-entropy and AdamW on CUDA.</p>
    <p className="text-sm text-muted">The historical CPU experiment is retained below. Active live checkpoint: <code>{r.checkpoint}</code>.</p>
    {!p ? <p role="status">Training evidence not imported yet. Run the Phase 2 Colab notebook and extract its export at the repository root.</p> : <>
      <div className="grid gap-3 sm:grid-cols-3"><MetricCard label="Selected test macro-F1" value={p.selected.macro_f1.toFixed(3)} /><MetricCard label="Selected test micro-F1" value={p.selected.micro_f1.toFixed(3)} /><MetricCard label="Validation-selected seed" value={String(p.selected.seed)} /></div>
      <p className="text-sm">{p.runs.length} contextual run(s); mean macro-F1 {p.macro_mean.toFixed(3)}{p.macro_std !== null ? ` ± ${p.macro_std.toFixed(3)}` : " (single run; no variability estimate)"}. GPU: {p.selected.device}. Parameters: {p.selected.params.toLocaleString()}.</p>
      <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr><th>Variant</th><th>Dev macro-F1</th><th>Test macro-F1</th><th>Test micro-F1</th></tr></thead><tbody>{[...p.runs,...p.ablation_runs].map(x=><tr key={x.variant}><td>{x.variant}</td><td>{x.dev_macro_f1.toFixed(3)}</td><td>{x.macro_f1.toFixed(3)}</td><td>{x.micro_f1.toFixed(3)}</td></tr>)}</tbody></table></div>
      <div className="space-y-2">{p.selected.labels.map(l=><div key={l} className="flex items-center gap-3 text-sm"><span className="w-24">{l}</span><div className="h-3 flex-1 rounded bg-accent-soft"><div className="h-3 rounded bg-accent" style={{width: `${100*p.selected.per_class[l].f1}%`}} /></div><span>{p.selected.per_class[l].f1.toFixed(3)}</span></div>)}</div>
      <p className="text-sm text-muted">Published 2019 joint SciBERT: 0.831 micro-F1 (not macro-F1). Different train exclusions/architecture; benchmark reference, not proof of present-day SOTA.</p>
    </>}
  </section>;
}
