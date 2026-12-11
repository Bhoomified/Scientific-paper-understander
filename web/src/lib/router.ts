import { useEffect, useState } from "react";

// A few routes do not need a router library: /, /paper/:id, /evaluation, /review/:model.
export const REVIEW_MODELS = ["m1"] as const;
export type ReviewModel = (typeof REVIEW_MODELS)[number];
export type Route = { name: "home" } | { name: "paper"; id: string } | { name: "evaluation" } | { name: "review"; model: ReviewModel };

export function parseRoute(path: string): Route {
  const m = path.match(/^\/paper\/([A-Za-z0-9]+)\/?$/);
  if (m) return { name: "paper", id: m[1] };
  if (path.startsWith("/evaluation")) return { name: "evaluation" };
  const r = path.match(/^\/review\/([a-z0-9]+)\/?$/);
  if (r && (REVIEW_MODELS as readonly string[]).includes(r[1])) return { name: "review", model: r[1] as ReviewModel };
  return { name: "home" };
}

export function navigate(path: string) {
  window.history.pushState({}, "", path);
  window.dispatchEvent(new PopStateEvent("popstate"));
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseRoute(window.location.pathname));
  useEffect(() => {
    const onPop = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  return route;
}
