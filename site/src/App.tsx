import { useEffect, useState } from "react";
import { Segmented } from "./components/Segmented";
import { loadSummary, type Summary } from "./data";
import { linkTo, useRoute, VIEWS, type View } from "./route";
import { AnatomyView } from "./views/AnatomyView";
import { LedgerView } from "./views/LedgerView";
import { MethodView } from "./views/MethodView";
import { PassageView } from "./views/PassageView";

const VIEW_LABELS: Record<View, string> = { ledger: "Ledger", passage: "Passage", anatomy: "Anatomy", method: "Method" };
const THEME_KEY = "lir-theme";

function storedTheme(): string | null {
  try {
    return window.localStorage.getItem(THEME_KEY);
  } catch {
    return null;
  }
}

function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState<string>(() => {
    const stored = storedTheme();
    if (stored === "light" || stored === "dark") return stored;
    return typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);
  const toggle = () => {
    const next = theme === "dark" ? "light" : "dark";
    try {
      window.localStorage.setItem(THEME_KEY, next);
    } catch {
      // The choice then lasts for this visit only.
    }
    setTheme(next);
  };
  return [theme, toggle];
}

export function App() {
  const [summary, setSummary] = useState<Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [route, setParams] = useRoute();
  const [theme, toggleTheme] = useTheme();
  useEffect(() => {
    loadSummary().then(setSummary).catch((problem: unknown) => setError(problem instanceof Error ? problem.message : String(problem)));
  }, []);

  const direction = summary?.directions.find((d) => d.id === route.params.d) ?? summary?.directions[0];
  const kept = route.params;
  return (
    <div className="app">
      <a className="skip" href="#main">Skip to the content</a>
      <header className="masthead">
        <div>
          <h1>Lost in Rotation</h1>
          <p className="lede">
            {summary
              ? `What survives when the mid-layer states of ${summary.models.A.name} and ${summary.models.B.name} are rotated into each other, token by token.`
              : "What survives when one language model's mid-layer states are rotated into another's, token by token."}
          </p>
        </div>
        <button type="button" className="theme" onClick={toggleTheme} aria-pressed={theme === "dark"}>
          Dark theme: {theme === "dark" ? "on" : "off"}
        </button>
      </header>
      <nav aria-label="Views" className="tabs">
        {VIEWS.map((view) => (
          <a key={view} href={linkTo(view, kept)} aria-current={route.view === view ? "page" : undefined}>
            {VIEW_LABELS[view]}
          </a>
        ))}
      </nav>
      <main id="main" tabIndex={-1}>
        {error && <p role="alert" className="error">The site's data could not be loaded: {error}</p>}
        {!summary && !error && <p>Loading.</p>}
        {summary && direction && (
          <>
            {route.view !== "method" && summary.directions.length > 1 && (
              <div className="filters">
                <Segmented
                  label="Direction"
                  options={summary.directions.map((d) => ({ id: d.id, label: d.label }))}
                  value={direction.id}
                  onChange={(id) => setParams({ d: id })}
                />
              </div>
            )}
            {route.view === "ledger" && <LedgerView summary={summary} direction={direction} />}
            {route.view === "passage" && <PassageView summary={summary} direction={direction} params={route.params} setParams={setParams} />}
            {route.view === "anatomy" && (
              <AnatomyView summary={summary} direction={direction} condition={route.params.c ?? "global"} onCondition={(id) => setParams({ c: id })} />
            )}
            {route.view === "method" && <MethodView summary={summary} />}
          </>
        )}
      </main>
    </div>
  );
}
