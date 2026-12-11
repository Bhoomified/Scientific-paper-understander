import { Background, MarkerType, ReactFlow, type Edge, type Node } from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { useMemo, useState } from "react";
import type { ConceptEdge, ConceptNode } from "@/lib/types";
import { ClaimItem } from "./ClaimItem";

const REL = { uses: "uses", improves: "improves", compares_with: "compares with" };

/** Key terms on a circle (at most 12), edges labelled uses / improves / compares with, each citing a paragraph. */
export function ConceptMap({ nodes, edges }: { nodes: ConceptNode[]; edges: ConceptEdge[] }) {
  const [selected, setSelected] = useState<number | null>(edges.length ? 0 : null);
  const flow = useMemo(() => {
    const r = Math.max(160, nodes.length * 34);
    const fn: Node[] = nodes.map((n, i) => {
      const a = (2 * Math.PI * i) / Math.max(nodes.length, 1) - Math.PI / 2;
      return {
        id: n.id, position: { x: r * Math.cos(a), y: r * Math.sin(a) }, data: { label: n.label },
        style: { borderRadius: 999, padding: "6px 12px", fontSize: 12, width: "auto", background: "var(--color-surface)",
          color: "var(--color-fg)", border: "1px solid var(--color-border)" },
      };
    });
    const fe: Edge[] = edges.map((e, i) => ({
      id: `e${i}`, source: e.source, target: e.target, label: REL[e.relation], markerEnd: { type: MarkerType.ArrowClosed },
      labelBgStyle: { fill: "var(--color-surface)" }, labelStyle: { fill: "var(--color-fg)", fontSize: 11 },
      style: { strokeWidth: selected === i ? 3 : 1.5, stroke: selected === i ? "var(--color-accent)" : "var(--color-muted)" },
    }));
    return { fn, fe };
  }, [nodes, edges, selected]);
  if (!edges.length) return <p className="text-sm text-muted">No concept relations could be verified.</p>;
  return (
    <div className="space-y-3">
      <div className="h-[380px] rounded-xl border border-border bg-surface-2/40">
        <ReactFlow nodes={flow.fn} edges={flow.fe} fitView nodesDraggable={false} nodesConnectable={false}
          proOptions={{ hideAttribution: true }} onEdgeClick={(_, e) => setSelected(Number(e.id.slice(1)))}>
          <Background gap={24} size={1} />
        </ReactFlow>
      </div>
      <ul className="grid gap-1 sm:grid-cols-2">
        {edges.map((e, i) => (
          <li key={i}>
            <button type="button" onClick={() => setSelected(i)} aria-pressed={selected === i}
              className={`w-full rounded-lg px-3 py-1.5 text-left text-xs ${selected === i ? "bg-accent-soft" : "hover:bg-surface-2"}`}>
              {nodes.find((n) => n.id === e.source)?.label} → <i>{REL[e.relation]}</i> → {nodes.find((n) => n.id === e.target)?.label}
            </button>
          </li>
        ))}
      </ul>
      {selected != null && edges[selected] && <ClaimItem as="div" claim={edges[selected].claim} className="bg-surface-2/60" />}
    </div>
  );
}
