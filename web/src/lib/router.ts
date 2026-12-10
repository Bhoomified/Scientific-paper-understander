import { useEffect, useState } from "react";

// A three-route app does not need a router library: /, /paper/:id, /evaluation.
export type Route = { name: "home" } | { name: "paper"; id: string } | { name: "evaluation" };

export function parseRoute(path: string): Route {
  const m = path.match(/^\/paper\/([A-Za-z0-9]+)\/?$/);
  if (m) return { name: "paper", id: m[1] };
  if (path.startsWith("/evaluation")) return { name: "evaluation" };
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
