import { motion } from "framer-motion";
import { ArrowRight, FileUp, Loader2, ShieldCheck, Sparkles, Terminal } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { navigate } from "@/lib/router";
import { useAppState } from "@/lib/state";
import type { Paper, Sample } from "@/lib/types";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";

export function SetupNotice() {
  const { info } = useAppState();
  if (!info?.setup.length) return null;
  return (
    <section className="card space-y-4 p-6 text-left" aria-labelledby="setup">
      <h2 id="setup" className="flex items-center gap-2 font-semibold"><Terminal className="h-4 w-4 text-accent" aria-hidden />{info.setup_required ? "Finish setting up" : "Optional setup"}</h2>
      <ul className="space-y-4">
        {info.setup.map((s) => (
          <li key={s.item} className="space-y-1.5">
            <p className="text-sm"><b>{s.item}</b> <span className="text-muted">— {s.why}</span></p>
            <pre className="overflow-x-auto rounded-lg bg-surface-2 px-3 py-2 font-mono text-xs">{s.commands.join("\n")}</pre>
          </li>
        ))}
      </ul>
      <p className="text-xs text-muted">
        {info.setup_required
          ? "You can continue now: options that cannot run are greyed out in Settings, and the baselines work without any training."
          : "Everything else is ready. The quick summary works without this step."}
      </p>
    </section>
  );
}

export function Landing() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [arxiv, setArxiv] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const { infoError } = useAppState();

  useEffect(() => { api.samples().then((s) => setSamples(s.samples)).catch(() => setSamples([])); }, []);

  async function open(label: string, load: () => Promise<Paper>) {
    setBusy(label);
    setError(null);
    try {
      const paper = await load();
      navigate(`/paper/${paper.paper_id}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }
  const onFile = (f?: File | null) => f && open("upload", () => api.upload(f));

  return (
    <main className="hero-glow min-h-full">
      <div className="mx-auto flex max-w-4xl flex-col items-center gap-10 px-6 pb-24 pt-20 text-center">
        <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.25 }} className="space-y-5">
          <span className="inline-flex items-center gap-2 rounded-full border border-border bg-surface px-3 py-1 text-xs text-muted">
            <ShieldCheck className="h-3.5 w-3.5 text-good" aria-hidden />Every claim cites the paper and is checked before you see it
          </span>
          <h1 className="text-4xl font-semibold tracking-tight sm:text-5xl">Understand a research paper,<br />and see why each sentence is true.</h1>
          <p className="mx-auto max-w-2xl text-lg text-muted">
            PaperTrace explains a paper at three levels (quick summary, deep explanation, visual) for your background,
            cites the paragraphs behind every statement and withholds what it cannot verify.
          </p>
        </motion.div>

        {infoError && <p role="alert" className="text-sm text-bad">The PaperTrace server is not reachable ({infoError}). Start it with <code>make demo</code>.</p>}

        <div className="grid w-full gap-4 md:grid-cols-[1.4fr_1fr]">
          <label htmlFor="pdf" onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); onFile(e.dataTransfer.files[0]); }}
            className={cn("card flex cursor-pointer flex-col items-center justify-center gap-3 border-2 border-dashed p-10 transition-colors duration-150",
              drag ? "border-accent bg-accent-soft" : "hover:border-accent/60")}>
            {busy === "upload" ? <Loader2 className="h-8 w-8 animate-spin text-accent" aria-hidden /> : <FileUp className="h-8 w-8 text-accent" aria-hidden />}
            <span className="font-medium">Drop a PDF here or click to choose</span>
            <span className="text-xs text-muted">Text PDFs up to 20 MB; parsed on your own server</span>
            <input ref={input} id="pdf" type="file" accept="application/pdf,.pdf" className="sr-only" data-testid="pdf-input"
              onChange={(e) => onFile(e.target.files?.[0])} />
          </label>
          <form className="card flex flex-col justify-center gap-3 p-6 text-left" onSubmit={(e) => { e.preventDefault(); if (arxiv.trim()) open("arxiv", () => api.arxiv(arxiv.trim())); }}>
            <label htmlFor="arxiv" className="text-sm font-medium">Or an arXiv paper</label>
            <input id="arxiv" value={arxiv} onChange={(e) => setArxiv(e.target.value)} placeholder="2105.03011 or an arxiv.org link"
              className="h-10 rounded-lg border border-border bg-surface px-3 text-sm" />
            <Button type="submit" variant="primary" disabled={!arxiv.trim() || busy !== null}>
              {busy === "arxiv" ? <Loader2 className="h-4 w-4 animate-spin" aria-hidden /> : <ArrowRight className="h-4 w-4" aria-hidden />}Explain
            </Button>
          </form>
        </div>
        {error && <p role="alert" className="text-sm text-bad">{error}</p>}

        {samples.length > 0 && (
          <section className="w-full space-y-3 text-left" aria-labelledby="samples">
            <h2 id="samples" className="flex items-center gap-2 text-sm font-semibold"><Sparkles className="h-4 w-4 text-accent" aria-hidden />Try a sample (CC BY 4.0)</h2>
            <div className="grid gap-3 md:grid-cols-3">
              {samples.map((s) => (
                <button key={s.id} type="button" disabled={!s.available || busy !== null} onClick={() => open(s.id, () => api.loadSample(s.id))}
                  title={s.available ? undefined : "Not downloaded yet: run make samples"}
                  className="card flex flex-col gap-2 p-4 text-left transition-transform duration-150 hover:-translate-y-0.5 disabled:opacity-50 disabled:hover:translate-y-0">
                  <span className="text-xs text-muted">{s.venue} · arXiv:{s.arxiv_id}</span>
                  <span className="line-clamp-2 text-sm font-medium">{s.title}</span>
                  <span className="line-clamp-1 text-xs text-muted">{s.authors}</span>
                  {busy === s.id && <Loader2 className="h-4 w-4 animate-spin text-accent" aria-hidden />}
                  {!s.available && <span className="text-xs text-warn">Run <code>make samples</code> to download</span>}
                </button>
              ))}
            </div>
          </section>
        )}
        <div className="w-full"><SetupNotice /></div>
      </div>
    </main>
  );
}
