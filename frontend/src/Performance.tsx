import { lazy, Suspense, useState } from "react";
import type { Metrics } from "./api";
import { available, dateLabel, percent } from "./format";

import Confidence from "./Confidence";
import History from "./History";
import report from "./performance.json";
import { fights, summarize } from "./performanceData";
import "./performance.css";

const Timeline = lazy(() => import("./Timeline"));
const Calibration = lazy(() => import("./Calibration"));
const high = summarize(70);

function Importance() {
  const [expanded, setExpanded] = useState(false);
  const [selected, setSelected] = useState(0);
  const collapsedCount = 5;
  const feature = report.features[selected];

  function toggleFeatures() {
    if (expanded && selected >= collapsedCount) setSelected(0);
    setExpanded(!expanded);
  }

  const change = (value: number) => (value > 0 ? "+" : "") + value.toFixed(4);

  return (
    <section className="panel importance">
      <h2>Feature importance</h2>
      <small>Change in log loss when one feature is shuffled. Larger increases mean the model relied more on that input.</small>
      {report.features.slice(0, expanded ? undefined : collapsedCount).map((item, index) => (
        <button key={item.label} onClick={() => setSelected(index)} aria-pressed={selected === index}>
          <span className="spread">{item.label}<b>{change(item.loss)}</b></span>
          <span className="meter">
            <i style={{ width: percent(Math.abs(item.loss) / report.features[0].loss) }}
              className={item.loss < 0 ? "negative" : ""} />
          </span>
        </button>
      ))}
      <small aria-live="polite">{change(feature.loss)} mean change · {feature.spread.toFixed(4)} SD across 20 shuffles.</small>
      <button className="toggle" onClick={toggleFeatures} aria-expanded={expanded}>
        {expanded ? "Show top five" : "View all " + report.features.length + " features"}
      </button>
    </section>
  );
}

function Method({ metrics: m }: { metrics: Metrics }) {
  const e = m.evaluation;
  const { train, test } = m.split;

  return (
    <section className="panel method">
      <h2>How predictions work</h2>
      <ol>
        {["Fight history", "Pre-fight differences", "Logistic regression", "Calibrated probabilities"].map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>

      <details>
        <summary>Technical evaluation metrics</summary>
        <p>Log loss <b>{e.log_loss.toFixed(4)}</b> penalizes confident misses more heavily.
          Brier score <b>{e.brier_score.toFixed(4)}</b> measures average squared probability error.</p>
        <p>ROC AUC <b>{e.roc_auc.toFixed(4)}</b> measures how well the model ranks winners above losers.</p>
      </details>

      <details>
        <summary>Training and testing</summary>
        <div className="track">
          <div style={{ width: percent(train.distinct_fights / (train.distinct_fights + test.distinct_fights)) }} />
        </div>
        <div className="periods">
          {[train, test].map((period) => (
            <div key={period.start}>
              <b>{period === train ? "Training" : "Test"} · {period.distinct_fights.toLocaleString("en-US")} fights</b>
              <small>{dateLabel(period.start)} – {dateLabel(period.end)}</small>
            </div>
          ))}
        </div>
        <p>Only earlier days contribute to a fighter’s history. Earlier test fights can update later records while the model stays frozen.
          Each fight counts once, including debutants. The live predictor requires prior experience.</p>
        <p>Elo updates ratings based on results and opponent strength. Smoothing pulls rates toward training averages when a fighter has little history.</p>
        <p>During walk-forward validation, earlier results guided regularization and probability calibration.
          The final test uses the selected model before manual weight adjustments. Some test events appeared in earlier project experiments.</p>
      </details>
    </section>
  );
}

export default function Performance({ metrics: m }: { metrics: Metrics }) {
  const { train, test } = m.split;
  if (m.model_version !== report.version || test.distinct_fights !== fights.length ||
      Math.abs(m.evaluation.accuracy - (summarize(50).accuracy ?? 0)) > 1e-10) {
    return <p role="alert">The performance report does not match the active model.</p>;
  }

  const cards = [
    ["Overall accuracy", percent(m.evaluation.accuracy), test.distinct_fights + " test fights"],
    ["70%+ confidence", available(high.accuracy, percent), high.credit + " of " + high.count + " correct"],
    ["Fights analyzed", (train.distinct_fights + test.distinct_fights).toLocaleString("en-US"), train.start.slice(0, 4) + "–" + test.end.slice(0, 4)],
    ["Model inputs", m.feature_order.length, "Pre-fight features"],
  ];

  return (
    <div className="performance">
      <div className="hero">
        <h1>Model performance</h1>
      </div>

      <div className="numbers">
        {cards.map(([label, value, detail]) => (
          <div key={label}><small>{label}</small><h2>{value}</h2><small>{detail}</small></div>
        ))}
      </div>

      <Confidence />
      <Suspense fallback={<p>Loading validation…</p>}><Timeline /></Suspense>
      <div className="charts">
        <Importance />
        <section className="panel">
          <h2>Calibration</h2>
          <Suspense fallback={<p>Loading calibration…</p>}><Calibration e={m.evaluation} /></Suspense>
          <small>The dashed line shows perfect calibration. Points below it mean fighters won less often than predicted.</small>
        </section>
      </div>
      <History />
      <Method metrics={m} />
    </div>
  );
}
