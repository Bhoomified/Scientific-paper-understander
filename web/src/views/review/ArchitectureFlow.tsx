import { Handle, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo, useState } from "react";
import type { M1Config } from "@/lib/types";
import { cn } from "@/lib/utils";

export type ArchBlock = { id: string; title: string; shape: string; params: number | null; what: string; why: string; contextOnly?: boolean };

const num = (v: unknown) => (typeof v === "number" ? v : null);

/** LSTM parameters for one direction, PyTorch layout (two bias vectors). */
const lstmDir = (input: number, hidden: number) => 4 * hidden * (input + hidden) + 8 * hidden;

/**
 * The blocks of the tiny M1 model exactly as src/papertrace/roles/model.py builds them, with parameter
 * counts computed from the config and vocabulary size (the page checks their sum against m1_model_stats.csv).
 */
export function m1Blocks(cfg: M1Config, vocab: number | null, withContext: boolean): ArchBlock[] {
  const m = cfg.model ?? {};
  const E = num(m.embed_dim), H = num(m.encoder_hidden), C = num(m.context_hidden), T = num(m.max_sentence_tokens), p = num(m.dropout);
  const sent = H !== null ? 2 * H : null;
  const ctxOut = withContext && C !== null ? 2 * C : sent;
  const blocks: ArchBlock[] = [
    { id: "tokens", title: "Word tokens", shape: `[sentences, ≤${T ?? "?"} tokens]`, params: 0,
      what: "Each sentence is lower-cased, split into words and mapped to ids from a vocabulary built on the training split (words seen at least twice).",
      why: "The tiny model starts from scratch, so it needs its own vocabulary; unknown words map to [UNK]." },
    { id: "embed", title: `Word embedding (${E ?? "?"}-d)`, shape: `[sentences, tokens, ${E ?? "?"}]`, params: vocab !== null && E !== null ? vocab * E : null,
      what: `A learned ${E ?? "?"}-dimensional vector per vocabulary word, followed by dropout ${p ?? "?"}.`,
      why: "Turns discrete words into vectors the network can learn from; it is the largest block because the vocabulary is large." },
    { id: "sent", title: `Sentence BiLSTM (${H ?? "?"} per direction)`, shape: `[sentences, tokens, ${sent ?? "?"}]`, params: E !== null && H !== null ? 2 * lstmDir(E, H) : null,
      what: "Reads the words of one sentence left-to-right and right-to-left (padding is skipped with packed sequences).",
      why: "Word order matters: \"we propose\" and \"they proposed\" signal different roles." },
    { id: "pool", title: "Mean pooling", shape: `[sentences, ${sent ?? "?"}]`, params: 0,
      what: "Averages the BiLSTM outputs over the real (non-padding) words of the sentence.",
      why: "Gives one fixed-size vector per sentence, whatever its length." },
  ];
  if (withContext) blocks.push({ id: "ctx", title: `Context BiLSTM (${C ?? "?"} per direction)`, shape: `[abstracts, sentences, ${ctxOut ?? "?"}]`, contextOnly: true,
    params: sent !== null && C !== null ? 2 * lstmDir(sent, C) : null,
    what: "Runs over the sequence of sentence vectors of one abstract, so each sentence also sees its neighbours.",
    why: "Roles follow a typical order (background → objective → method → result); the neighbours disambiguate a sentence that is unclear on its own." });
  blocks.push(
    { id: "drop", title: `Dropout (${p ?? "?"})`, shape: `[…, ${ctxOut ?? "?"}]`, params: 0,
      what: "Randomly zeroes features during training only.", why: "Reduces over-fitting on a small dataset." },
    { id: "head", title: "Linear → 5 roles", shape: "[sentences, 5]", params: ctxOut !== null ? ctxOut * 5 + 5 : null,
      what: "One score per role; softmax turns the scores into probabilities.", why: "The five CSAbstruct labels: background, objective, method, result, other." },
  );
  return blocks;
}

export const totalParams = (b: ArchBlock[]) => (b.some((x) => x.params === null) ? null : b.reduce((a, x) => a + (x.params ?? 0), 0));

type BlockNode = Node<{ block: ArchBlock; selected: boolean }>;

function BlockCard({ data }: NodeProps<BlockNode>) {
  const b = data.block;
  return (
    <div className={cn("w-64 rounded-xl border bg-surface px-3 py-2 text-left shadow-sm transition-colors duration-150",
      data.selected ? "border-accent ring-2 ring-accent/40" : "border-border", b.contextOnly && "border-dashed")}>
      <Handle type="target" position={Position.Top} className="!bg-border" />
      <div className="flex items-center justify-between gap-2 text-[11px] text-muted">
        <span className="font-mono">{b.shape}</span>
        {b.contextOnly && <span className="rounded bg-accent-soft px-1 text-fg">context</span>}
      </div>
      <div className="mt-0.5 text-sm font-medium leading-snug">{b.title}</div>
      <Handle type="source" position={Position.Bottom} className="!bg-border" />
    </div>
  );
}

const nodeTypes = { block: BlockCard };

export function ArchitectureFlow({ blocks }: { blocks: ArchBlock[] }) {
  const [sel, setSel] = useState(blocks.find((b) => b.contextOnly)?.id ?? blocks[0]?.id);
  const { nodes, edges } = useMemo(() => {
    const nodes: BlockNode[] = blocks.map((b, i) => ({ id: b.id, type: "block", position: { x: 0, y: i * 104 + (blocks.findIndex((x) => x.contextOnly) >= 0 && i > blocks.findIndex((x) => x.contextOnly) ? 24 : 0) }, data: { block: b, selected: b.id === sel }, draggable: false }));
    const edges: Edge[] = blocks.slice(1).map((b, i) => ({ id: `${blocks[i].id}-${b.id}`, source: blocks[i].id, target: b.id, style: { stroke: "var(--color-muted)" } }));
    return { nodes, edges };
  }, [blocks, sel]);
  const cur = blocks.find((b) => b.id === sel);
  return (
    <div className="grid gap-4 lg:grid-cols-[18rem_minmax(0,1fr)]">
      <div className="h-[42rem] overflow-hidden rounded-xl border border-border bg-surface-2/40" aria-hidden>
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.08 }}
          nodesConnectable={false} panOnDrag={false} zoomOnScroll={false} zoomOnPinch={false} zoomOnDoubleClick={false} preventScrolling={false}
          onNodeClick={(_, n) => setSel(n.id)} proOptions={{ hideAttribution: true }} />
      </div>
      <div className="space-y-3">
        <ol className="flex flex-wrap gap-1.5" aria-label="Architecture blocks">
          {blocks.map((b, i) => (
            <li key={b.id}>
              <button type="button" aria-pressed={b.id === sel} onClick={() => setSel(b.id)}
                className={cn("rounded-lg border px-2.5 py-1 text-xs transition-colors duration-150",
                  b.id === sel ? "border-accent bg-accent-soft font-medium" : "border-border text-muted hover:bg-surface-2")}>
                {i + 1}. {b.title}
              </button>
            </li>
          ))}
        </ol>
        {cur && (
          <div className="card space-y-3 p-5" data-testid="arch-detail" aria-live="polite">
            <h4 className="text-base font-semibold">{cur.title}</h4>
            <dl className="grid grid-cols-[7rem_minmax(0,1fr)] gap-x-3 gap-y-2 text-sm">
              <dt className="text-muted">Output shape</dt><dd className="font-mono text-xs leading-6">{cur.shape}</dd>
              <dt className="text-muted">Parameters</dt><dd className="tabular-nums">{cur.params === null ? "Not available" : cur.params.toLocaleString("en-US")}</dd>
              <dt className="text-muted">What it does</dt><dd className="leading-relaxed">{cur.what}</dd>
              <dt className="text-muted">Why it is there</dt><dd className="leading-relaxed">{cur.why}</dd>
            </dl>
          </div>
        )}
        <p className="text-xs text-muted">Click a block in the diagram or a button above. Shapes use the tiny config; parameter counts are computed from the config and the checkpoint's vocabulary size.</p>
      </div>
    </div>
  );
}
