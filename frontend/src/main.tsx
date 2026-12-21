import { lazy, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import { api, type Coverage, type Metrics } from "./api";
import { dateLabel } from "./format";
import Predictor from "./Predictor";
import "@fontsource-variable/inter";
import "@fontsource/barlow-condensed/700.css";
import "./style.css";

const Calibration = lazy(() => import("./Calibration"));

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

const pct = (n: number) => (100 * n).toFixed(2) + "%";

function Model() {
  const { data: m, error, again } = useResource<Metrics>(api.metrics);

  if (!m) {
    if (error) return <button onClick={again}>{error} Retry</button>;
    return <p>Loading evaluation…</p>;
  }

  const e = m.evaluation;
  const trainingFights = m.split.train.distinct_fights;
  const totalFights = trainingFights + m.split.test.distinct_fights;
  const trainingPercent = (100 * trainingFights) / totalFights;

  const scores: [string, number][] = [
    [m.feature_order.length + "-feature model", e.accuracy],
    ["Win rate only", e.win_rate_only_logistic_regression.accuracy],
    ["Higher win rate", e.win_rate_heuristic.accuracy],
    ["Neutral baseline", e.neutral_baseline.accuracy],
  ];

  return (
    <>
      <div className="hero">
        <div className="eyebrow">02 / {m.model_version}</div>
        <h1>
          Model metrics<span>.</span>
        </h1>
        <p>Logistic regression · {m.feature_order.length} pre-fight features · Chronological evaluation</p>
      </div>

      <div className="numbers">
        {[
          ["Accuracy", pct(e.accuracy)],
          ["Test fights", m.split.test.distinct_fights.toLocaleString("en-US")],
          ["Log loss", e.log_loss.toFixed(4)],
          ["Brier score", e.brier_score.toFixed(4)],
        ].map(([key, value]) => (
          <div key={key}>
            <small>{key}</small>
            <h2>{value}</h2>
          </div>
        ))}
      </div>

      <div className="charts">
        <section className="panel">
          <h2>Accuracy by model</h2>

          {scores.map(([label, value]) => (
            <div className="score" key={label}>
              {label}
              <b className="float-right">{pct(value)}</b>
              <div>
                <i style={{ width: value * 100 + "%" }} />
              </div>
            </div>
          ))}
        </section>

        <section className="panel">
          <h2>Calibration</h2>
          <small>Observed win rate vs. predicted probability</small>

          <Suspense fallback={<div className="chart">Loading chart…</div>}>
            <Calibration e={e} />
          </Suspense>
          <small>Dashed line = perfect calibration</small>
        </section>
      </div>

      <section className="panel">
        <h2>Training & testing</h2>

        <div className="track">
          <div style={{ width: trainingPercent + "%" }} />
        </div>

        <div className="periods">
          {(["train", "test"] as const).map((k) => (
            <div key={k}>
              <b>
                {k === "train" ? "Training" : "Test"} · {m.split[k].distinct_fights.toLocaleString("en-US")} fights
              </b>
              <small>
                {dateLabel(m.split[k].start)} – {dateLabel(m.split[k].end)}
              </small>
            </div>
          ))}
        </div>

        <p className="note">
          Scores cover the trained model before any manual weight adjustments. Bar widths show fight counts. Each test fight was scored in both orders, producing{" "}
          {e.evaluation_rows.toLocaleString("en-US")} evaluation rows.
        </p>
      </section>
    </>
  );
}

function App() {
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
            <NavLink to="/metrics">Model metrics</NavLink>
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
          <Route path="*" element={<Predictor />} />
        </Routes>

        <footer>
          {data && (
            <>
              Data through {dateLabel(data.data_through)} · {data.model_version}
            </>
          )}{" "}
        </footer>
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
