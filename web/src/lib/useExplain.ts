import { useCallback, useEffect, useRef, useState } from "react";
import { streamExplain } from "./api";
import type { Choices, Level, LevelResult, ReaderProfile, StageStatus } from "./types";

export const resultKey = (level: Level, choices: Choices, profile: ReaderProfile) => JSON.stringify([level, choices, profile]);

export interface Run { result: LevelResult | null; error: string | null; status: Record<string, StageStatus>; details: Record<string, string>; running: boolean }
const EMPTY: Run = { result: null, error: null, status: {}, details: {}, running: false };
const STARTING: Run = { ...EMPTY, running: true, status: { parse: "running" } };

/** Runs one level through POST /explain (streamed) and keeps every finished result in memory, so switching back
 *  to a level is instant (the server also caches across sessions). */
export function useExplain(paperId: string, level: Level, choices: Choices, profile: ReaderProfile, enabled: boolean) {
  const [runs, setRuns] = useState<Record<string, Run>>({});
  const key = resultKey(level, choices, profile);
  const started = useRef(new Set<string>());
  const aborts = useRef(new Map<string, AbortController>());

  const launch = useCallback((k: string, args: { paperId: string; level: Level; choices: Choices; profile: ReaderProfile }, refresh: boolean) => {
    aborts.current.get(k)?.abort();
    const ctrl = new AbortController();
    aborts.current.set(k, ctrl);
    const patch = (f: (r: Run) => Run) => setRuns((all) => ({ ...all, [k]: f(all[k] ?? STARTING) }));
    streamExplain({ ...args, refresh }, (e) => patch((r) => ({
      ...r, status: { ...r.status, [e.stage]: e.status }, details: { ...r.details, [e.stage]: e.detail },
    })), ctrl.signal)
      .then((result) => patch((r) => ({ ...r, result, running: false, error: result.meta.error ?? null })))
      .catch((err: Error) => {
        if (err.name === "AbortError") return;
        patch((r) => ({ ...r, running: false, error: err.message,
          status: Object.fromEntries(Object.entries(r.status).map(([s, v]) => [s, v === "running" ? "error" : v])) }));
      });
  }, []);

  useEffect(() => {
    if (!enabled || started.current.has(key)) return;
    started.current.add(key);
    launch(key, { paperId, level, choices, profile }, false);
  }, [enabled, key, paperId, level, choices, profile, launch]);

  useEffect(() => {
    const all = aborts.current;
    const seen = started.current;
    return () => {  // unmount (or StrictMode's simulated one): stop streams and allow a fresh start on remount
      all.forEach((c) => c.abort());
      seen.clear();
    };
  }, []);

  const rerun = useCallback(() => {
    setRuns((all) => ({ ...all, [key]: STARTING }));
    launch(key, { paperId, level, choices, profile }, true);
  }, [key, paperId, level, choices, profile, launch]);

  const run = runs[key] ?? (enabled ? STARTING : EMPTY);
  const done = Object.fromEntries(Object.entries(runs).filter(([, r]) => r.result).map(([k, r]) => [k, r.result as LevelResult]));
  return { run, rerun, done };
}
