import { Check } from "lucide-react";
import type { ReaderProfile } from "@/lib/types";
import { OUR_COURSE } from "@/lib/storage";
import { cn } from "@/lib/utils";
import { Button } from "./ui/button";
import { Segmented } from "./ui/segmented";

export const TOPICS: { value: string; label: string }[] = [
  { value: "python", label: "Python" }, { value: "linear_algebra", label: "Linear algebra" },
  { value: "probability", label: "Probability" }, { value: "cnn", label: "CNNs" }, { value: "rnn_lstm", label: "RNN/LSTM" },
  { value: "transformers", label: "Transformers" }, { value: "attention", label: "Attention" },
  { value: "embeddings", label: "Embeddings" }, { value: "rag", label: "RAG" },
  { value: "fine_tuning", label: "Fine-tuning/LoRA" }, { value: "eval_metrics", label: "Evaluation metrics" },
];

/** Who is reading: changes vocabulary, which terms get defined and which analogies are picked. */
export function ProfilePanel({ profile, onChange }: { profile: ReaderProfile; onChange: (p: ReaderProfile) => void }) {
  const toggle = (t: string) => onChange({
    ...profile,
    known_topics: profile.known_topics.includes(t) ? profile.known_topics.filter((x) => x !== t) : [...profile.known_topics, t],
  });
  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <p className="text-sm font-medium" id="lvl">Level</p>
        <Segmented label="Reader level" layoutId="profile-level" value={profile.level} onChange={(v) => onChange({ ...profile, level: v as ReaderProfile["level"] })}
          segments={[{ value: "beginner", label: "Beginner" }, { value: "undergraduate", label: "Undergraduate" }, { value: "researcher", label: "Researcher" }]} />
        <p className="text-xs text-muted">Beginner: school or first year. Undergraduate: CS/AI students. Researcher: compact and precise.</p>
      </div>
      <div className="space-y-2">
        <p className="text-sm font-medium" id="topics">Topics I already know</p>
        <div className="flex flex-wrap gap-2" role="group" aria-labelledby="topics">
          {TOPICS.map((t) => {
            const on = profile.known_topics.includes(t.value);
            return (
              <button key={t.value} type="button" aria-pressed={on} onClick={() => toggle(t.value)}
                className={cn("inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs font-medium transition-colors duration-150",
                  on ? "border-accent bg-accent-soft text-fg" : "border-border text-muted hover:text-fg")}>
                {on && <Check className="h-3 w-3" aria-hidden />}{t.label}
              </button>
            );
          })}
        </div>
        <label className="block space-y-1 pt-1">
          <span className="text-xs text-muted">Anything else (optional)</span>
          <textarea value={profile.free_text} maxLength={300} rows={2}
            onChange={(e) => onChange({ ...profile, free_text: e.target.value })}
            className="w-full rounded-lg border border-border bg-surface px-3 py-2 text-sm"
            placeholder="e.g. I know graph neural networks; please explain statistics gently." />
        </label>
      </div>
      <div className="space-y-2">
        <p className="text-sm font-medium">Preferred style</p>
        <Segmented label="Preferred style" layoutId="profile-style" value={profile.style} onChange={(v) => onChange({ ...profile, style: v as ReaderProfile["style"] })}
          segments={[{ value: "analogies", label: "More analogies" }, { value: "technical", label: "More detail" }, { value: "visuals", label: "More visuals" }]} />
      </div>
      <Button variant="secondary" onClick={() => onChange(OUR_COURSE)}>Use the “Our course” preset</Button>
      <p className="text-xs text-muted">Saved in this browser only. The profile changes how explanations are written, never what counts as verified.</p>
    </div>
  );
}
