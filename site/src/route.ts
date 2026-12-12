import { useCallback, useEffect, useState } from "react";

export const VIEWS = ["ledger", "passage", "anatomy", "method"] as const;
export type View = (typeof VIEWS)[number];

export interface Route {
  view: View;
  params: Record<string, string>;
}

export function parseHash(hash: string): Route {
  const [path = "", query = ""] = hash.replace(/^#\/?/, "").split("?");
  const view = (VIEWS as readonly string[]).includes(path) ? (path as View) : "ledger";
  return { view, params: Object.fromEntries(new URLSearchParams(query)) };
}

export function formatHash(route: Route): string {
  const query = new URLSearchParams(route.params).toString();
  return `#/${route.view}${query ? `?${query}` : ""}`;
}

/** The view and its settings, kept in the address so that a link reopens the same passage and map. */
export function useRoute(): [Route, (params: Record<string, string | null>) => void] {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const setParams = useCallback((changes: Record<string, string | null>) => {
    const current = parseHash(window.location.hash);
    const params = { ...current.params };
    for (const [key, value] of Object.entries(changes)) {
      if (value === null) delete params[key];
      else params[key] = value;
    }
    const next = { view: current.view, params };
    window.history.replaceState(null, "", formatHash(next));
    setRoute(next);
  }, []);
  return [route, setParams];
}

export function linkTo(view: View, params: Record<string, string>): string {
  return formatHash({ view, params });
}
