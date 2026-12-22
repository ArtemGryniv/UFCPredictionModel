import { useState } from "react";
import { available, percent } from "./format";
import { summarize } from "./performanceData";

const bands = [50, 60, 70, 80].map((min) => ({
  label: min === 80 ? "80%+" : min + "% - " + (min + 10) + "%",
  min,
  ...summarize(min, min === 80 ? 101 : min + 10),
}));

export default function Confidence() {
  const [minimum, setMinimum] = useState(70);
  const stats = summarize(minimum);

  return (
    <section className="panel explorer">
      <h2>Confidence explorer</h2>
      <small>
        Confidence is the predicted win probability for the favored fighter. Move the slider to see how often
        the model was right in test fights at or above that confidence level.
      </small>

      <div className="explorer-grid">
        <div>
          <label className="spread" htmlFor="minimum">Minimum confidence <b>{minimum}%</b></label>
          <input id="minimum" type="range" min={50} max={90} value={minimum}
            aria-valuetext={minimum + "%"} onChange={(e) => setMinimum(Number(e.target.value))} />

          <div className="readout" aria-live="polite">
            <div><b>{available(stats.accuracy, percent)}</b>Accuracy</div>
            <div><b>{stats.credit} / {stats.count}</b>Correct</div>
            <div><b>{percent(stats.coverage)}</b>Coverage</div>
          </div>

          {stats.count === 0 && <small>No test fights reached this threshold.</small>}
          {stats.count > 0 && stats.count < 50 && <small>Small sample. A few fights can change this rate considerably.</small>}
        </div>
        <div>
          <h3>Accuracy by confidence band</h3>
          {bands.map((band) => (
            <button className="band" key={band.min} onClick={() => setMinimum(band.min)}
              aria-label={"Set minimum confidence to " + band.min + "%"}>
              <span>{band.label}</span>
              <span className="meter"><i style={{ width: percent(band.accuracy ?? 0) }} /></span>
              <b>{available(band.accuracy, percent)}</b>
              <span>{band.count} fights</span>
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
