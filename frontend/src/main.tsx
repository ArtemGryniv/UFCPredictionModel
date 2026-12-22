import { lazy, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useMatch } from "react-router-dom";
import { api, type Coverage, type Metrics } from "./api";
import { dateLabel } from "./format";
import Predictor from "./Predictor";
import PersonalNote from "./PersonalNote";
import "@fontsource-variable/inter";
import "@fontsource/barlow-condensed/700.css";
import "./style.css";

const Performance = lazy(() => import("./Performance"));

function useResource<T>(fetcher: (s: AbortSignal) => Promise<T>) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const [attempt, retry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setError("");

    fetcher(controller.signal)
      .then((x) => {
        if (!controller.signal.aborted) setData(x);
      })
      .catch((e) => {
        if (!controller.signal.aborted) setError(e.message);
      });

    return () => controller.abort();
  }, [attempt, fetcher]);

  return { data, error, again: () => retry((x) => x + 1) };
}

function Model() {
  const { data: m, error, again } = useResource<Metrics>(api.metrics);

  if (!m) {
    if (error) return <button onClick={again}>{error} Retry</button>;
    return <p>Loading evaluation…</p>;
  }

  return (
    <Suspense fallback={<p>Loading performance…</p>}>
      <Performance metrics={m} />
    </Suspense>
  );
}

function App() {
  const isPersonalNote = useMatch("/personal-note");
  const { data, error, again } = useResource<Coverage>(api.health);

  return (
    <>
      <header>
        <div className="wrap">
          <div className="brand">
            <svg width="34" height="36" viewBox="0 0 40 40" aria-hidden="true">
              <path d="M13 2H27L38 13V27L27 38H13L2 27V13Z" stroke="#ff574f" fill="none" strokeWidth="3" />
              <path d="M9 26L16 14H21L14 26ZM18 26L25 14H30L23 26Z" fill="white" />
            </svg>
            Octagon <span>Analytics</span>
          </div>

          <nav>
            <NavLink to="/">Predictor</NavLink>
            <NavLink to="/metrics">Model Performance</NavLink>
            <NavLink to="/personal-note">A Personal Note</NavLink>
          </nav>
        </div>
      </header>

      <main className="wrap">
        {error && (
          <p role="alert">
            {error} <button onClick={again}>Retry</button>
          </p>
        )}

        <Routes>
          <Route path="/metrics" element={<Model />} />
          <Route path="/personal-note" element={<PersonalNote />} />
          <Route path="*" element={<Predictor />} />
        </Routes>

        {!isPersonalNote && data && <footer>Data through {dateLabel(data.data_through)}</footer>}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
