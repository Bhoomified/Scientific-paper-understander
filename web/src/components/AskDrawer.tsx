import { Send } from "lucide-react";
import { useState } from "react";
import { api } from "@/lib/api";
import type { Answer, Choices } from "@/lib/types";
import { ClaimItem } from "./ClaimItem";
import { Button } from "./ui/button";
import { Sheet } from "./ui/sheet";

export function AskDrawer({ open, onOpenChange, paperId, choices }: { open: boolean; onOpenChange: (o: boolean) => void; paperId: string; choices: Choices }) {
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [items, setItems] = useState<(Answer | { question: string; error: string })[]>([]);
  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!q.trim() || busy) return;
    setBusy(true);
    try {
      const a = await api.ask(paperId, q.trim(), choices);
      setItems((x) => [a, ...x]);
      setQ("");
    } catch (err) {
      setItems((x) => [{ question: q, error: (err as Error).message }, ...x]);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Sheet open={open} onOpenChange={onOpenChange} title="Ask the paper" description="Answers cite paragraphs and go through the verifier.">
      <form onSubmit={submit} className="flex gap-2">
        <label htmlFor="ask" className="sr-only">Question</label>
        <input id="ask" value={q} onChange={(e) => setQ(e.target.value)} maxLength={1000} placeholder="Which datasets do they use?"
          className="h-10 flex-1 rounded-lg border border-border bg-surface px-3 text-sm" />
        <Button type="submit" variant="primary" size="icon" disabled={busy} aria-label="Ask"><Send className="h-4 w-4" aria-hidden /></Button>
      </form>
      <ul className="mt-6 space-y-5">
        {items.map((a, i) => (
          <li key={i} className="space-y-1">
            <p className="text-sm font-medium">{a.question}</p>
            {"error" in a ? <p className="text-sm text-bad">{a.error}</p>
              : <ClaimItem as="div" claim={{ text: a.answer, cites: a.cites, verified: Boolean(a.verified), score: a.score, status: a.status, original_text: null, field: null }} className="bg-surface-2/60" />}
          </li>
        ))}
      </ul>
    </Sheet>
  );
}
