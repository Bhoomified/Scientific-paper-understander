import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { sanitizeChoices } from "@/components/SettingsPanel";
import { api } from "./api";
import { CHOICES_KEY, DEFAULT_CHOICES, isChoices, isProfile, load, OUR_COURSE, PROFILE_KEY, save } from "./storage";
import type { Choices, ComponentsInfo, Level, ReaderProfile } from "./types";

interface AppState {
  info: ComponentsInfo | null;
  infoError: string | null;
  refreshInfo: () => Promise<void>;
  choices: Choices;
  setChoices: (c: Choices) => void;
  profile: ReaderProfile;
  setProfile: (p: ReaderProfile) => void;
  applyPreset: (key: string) => Choices | undefined;
}

const Ctx = createContext<AppState | null>(null);

/** Levels each generator can write: the extractive baseline copies sentences, so only the quick summary. */
export const levelsFor = (generator: Choices["generator"]): Level[] =>
  generator === "extractive" ? ["summary"] : ["summary", "deep", "visual"];

export function AppStateProvider({ children }: { children: ReactNode }) {
  const [info, setInfo] = useState<ComponentsInfo | null>(null);
  const [infoError, setInfoError] = useState<string | null>(null);
  const [choices, setChoicesState] = useState<Choices>(() => load(CHOICES_KEY, DEFAULT_CHOICES, isChoices));
  const [profile, setProfileState] = useState<ReaderProfile>(() => load(PROFILE_KEY, OUR_COURSE, isProfile));

  const setChoices = useCallback((c: Choices) => { setChoicesState(c); save(CHOICES_KEY, c); }, []);
  const setProfile = useCallback((p: ReaderProfile) => { setProfileState(p); save(PROFILE_KEY, p); }, []);

  const refreshInfo = useCallback(() => api.components().then((next) => {
    setInfo(next);
    setInfoError(null);
    setChoicesState((c) => sanitizeChoices(c, next));
  }, (e: Error) => setInfoError(e.message)), []);

  useEffect(() => {
    let live = true;
    api.components().then((next) => {
      if (!live) return;
      setInfo(next);
      setChoicesState((c) => sanitizeChoices(c, next));
    }, (e: Error) => live && setInfoError(e.message));
    return () => { live = false; };
  }, []);

  const applyPreset = useCallback((key: string) => {
    const preset = info?.presets.find((p) => p.key === key);
    if (preset) setChoices(preset.choices);
    return preset?.compare_with;
  }, [info, setChoices]);

  const value = useMemo(() => ({ info, infoError, refreshInfo, choices, setChoices, profile, setProfile, applyPreset }),
    [info, infoError, refreshInfo, choices, setChoices, profile, setProfile, applyPreset]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useAppState(): AppState {
  const v = useContext(Ctx);
  if (!v) throw new Error("useAppState must be used inside <AppStateProvider>");
  return v;
}
