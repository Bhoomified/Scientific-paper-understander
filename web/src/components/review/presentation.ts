import { useEffect, useState } from "react";

export const PRESENTATION_KEY = "papertrace.presentation";

function initial(): boolean {
  try {
    return window.localStorage.getItem(PRESENTATION_KEY) === "1";
  } catch {
    return false;
  }
}

/** Presentation mode toggles a class on <html>; it is remembered in localStorage (guarded). */
export function usePresentationMode(): [boolean, (on: boolean) => void] {
  const [on, setOn] = useState(initial);
  useEffect(() => {
    document.documentElement.classList.toggle("presentation", on);
    try {
      window.localStorage.setItem(PRESENTATION_KEY, on ? "1" : "0");
    } catch {
      /* storage unavailable */
    }
    return () => document.documentElement.classList.remove("presentation");
  }, [on]);
  return [on, setOn];
}
