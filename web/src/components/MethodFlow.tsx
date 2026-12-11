import { Background, Controls, Handle, MarkerType, Position, ReactFlow, type Edge, type Node, type NodeProps } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo, useState } from "react";
import type { MethodStep } from "@/lib/types";
import { ClaimItem } from "./ClaimItem";
import { STATUS } from "./StatusBadge";

type StepNode = Node<{ step: MethodStep; index: number; selected: boolean }>;

function StepCard({ data }: NodeProps<StepNode>) {
  const S = STATUS[data.step.detail.status];
  return (
    <div className={`w-52 rounded-xl border bg-surface px-3 py-2 text-left shadow-sm transition-colors ${data.selected ? "border-accent ring-2 ring-accent/40" : "border-border"}`}>
      <Handle type="target" position={Position.Top} className="!bg-border" />
      <div className="flex items-center justify-between gap-2 text-[11px] text-muted">
        <span>Step {data.index + 1}</span>
        <span className="flex items-center gap-1"><S.icon className="h-3 w-3" aria-hidden />{S.label}</span>
      </div>
      <div className="mt-0.5 text-sm font-medium leading-snug">{data.step.label}</div>
      <Handle type="source" position={Position.Bottom} className="!bg-border" />
    </div>
  );
}

/** Longest-path layering, top to bottom; steps on the same layer sit side by side. */
export function layoutSteps(steps: MethodStep[]): Record<string, { x: number; y: number }> {
  const layer: Record<string, number> = Object.fromEntries(steps.map((s) => [s.id, 0]));
  for (let pass = 0; pass < steps.length; pass++) {
    for (const s of steps) for (const n of s.next) if (n in layer && layer[n] < layer[s.id] + 1) layer[n] = layer[s.id] + 1;
  }
  const rows: Record<number, string[]> = {};
  for (const s of steps) (rows[layer[s.id]] ??= []).push(s.id);
  const pos: Record<string, { x: number; y: number }> = {};
  for (const [l, ids] of Object.entries(rows)) {
    ids.forEach((id, i) => { pos[id] = { x: (i - (ids.length - 1) / 2) * 240, y: Number(l) * 110 }; });
  }
  return pos;
}

const nodeTypes = { step: StepCard };

/** The method as a flowchart built from validated JSON; click a step to see its verified detail and evidence. */
export function MethodFlow({ steps }: { steps: MethodStep[] }) {
  const [selected, setSelected] = useState<string | null>(steps[0]?.id ?? null);
  const { nodes, edges } = useMemo(() => {
    const pos = layoutSteps(steps);
    const nodes: StepNode[] = steps.map((s, i) => ({
      id: s.id, type: "step", position: pos[s.id], data: { step: s, index: i, selected: s.id === selected },
      ariaLabel: `Step ${i + 1}: ${s.label}`,
    }));
    const ids = new Set(steps.map((s) => s.id));
    const edges: Edge[] = steps.flatMap((s) => s.next.filter((n) => ids.has(n)).map((n) => ({
      id: `${s.id}-${n}`, source: s.id, target: n, markerEnd: { type: MarkerType.ArrowClosed }, style: { strokeWidth: 2 },
    })));
    return { nodes, edges };
  }, [steps, selected]);
  if (!steps.length) return <p className="text-sm text-muted">No method steps could be verified.</p>;
  const current = steps.find((s) => s.id === selected);
  const height = Math.min(520, 140 + 110 * Math.max(...Object.values(layoutSteps(steps)).map((p) => p.y / 110)));
  return (
    <div className="space-y-3">
      <div style={{ height }} className="rounded-xl border border-border bg-surface-2/40">
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.2 }}
          nodesDraggable={false} nodesConnectable={false} proOptions={{ hideAttribution: true }}
          onNodeClick={(_, n) => setSelected(n.id)}>
          <Background gap={24} size={1} />
          <Controls showInteractive={false} />
        </ReactFlow>
      </div>
      {current && <ClaimItem as="div" claim={current.detail} className="bg-surface-2/60" />}
    </div>
  );
}
