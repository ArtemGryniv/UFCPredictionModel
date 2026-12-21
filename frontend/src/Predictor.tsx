import { useEffect, useRef, useState } from "react";
import { ArrowLeftRight, ArrowRight, RotateCcw, ChevronRight } from "lucide-react";
import { Link } from "react-router-dom";
import { api, type Fighter, type Prediction } from "./api";
import { winProbability, dateLabel } from "./format";
import { FighterSearch } from "./FighterSearch";
import { WeightNotice } from "./WeightNotice";
import { Comparison } from "./Comparison";
import { Explanation } from "./Explanation";

export { Comparison };

export function Result({ result: r }: { result: Prediction }) {
  const a = r.fighter_a_probability;
  const b = r.fighter_b_probability;
  const adjusted = r.weight_adjustment?.applied;
  const favorite = a > b ? r.fighter_a.label : r.fighter_b.label;

  return (
    <section className="panel result" aria-live="polite">
      <div className="eyebrow">{adjusted ? "Weight-adjusted estimate" : "Win probability"}</div>

      <div className="flex justify-between gap-4">
        <h2>
          {r.fighter_a.label}
          <em>{winProbability(a)}</em>
        </h2>
        <h2>
          {r.fighter_b.label}
          <em>{winProbability(b)}</em>
        </h2>
      </div>

      <div className="track">
        <div style={{ width: 100 * a + "%" }} />
      </div>
      <p>{a === b ? "Even matchup" : (adjusted ? "Adjusted favorite · " : "Model favorite · ") + favorite}</p>
      <WeightNotice result={r} />
      <small>
        Historical estimate · Data through {dateLabel(r.data_through)} ·{" "}
        <Link to="/metrics">{r.model_version} ↗</Link>
      </small>
    </section>
  );
}

export default function Predictor() {
  const [a, setA] = useState<Fighter | null>(null);
  const [b, setB] = useState<Fighter | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reset, setReset] = useState(0);

  const active = useRef<AbortController | null>(null);

  useEffect(() => () => active.current?.abort(), []);

  function clear() {
    active.current?.abort();
    setBusy(false);
    setError("");
    setResult(null);
  }

  function pair(x: Fighter | null, y: Fighter | null) {
    clear();
    setA(x);
    setB(y);
    setReset((n) => n + 1);
  }

  async function run(example = false) {
    clear();

    const controller = new AbortController();
    active.current = controller;
    setBusy(true);

    try {
      const data = await api.predict(
        example ? "07f72a2a7591b409" : a!.id,
        example ? "d967f0128c323de6" : b!.id,
        controller.signal,
      );
      if (controller.signal.aborted) return;

      pair(data.fighter_a, data.fighter_b);
      setResult(data);
    } catch (e) {
      if (!controller.signal.aborted) {
        setError((e as Error).message);
        setBusy(false);
      }
    }
  }

  return (
    <>
      <div className="hero">
        <div className="eyebrow">01 / Matchup lab</div>
        <h1>
          Matchup predictor<span>.</span>
        </h1>
        <p>Choose two fighters to compare their records and estimate win probabilities.</p>
      </div>

      <div className="panel arena">
        <div className="corners">
          <FighterSearch
            key={"a" + reset + a?.id}
            color="Red"
            selected={a}
            other={b?.id}
            onSelect={(f) => {
              clear();
              setA(f?.id === b?.id ? null : f);
            }}
          />
          <button className="swap" disabled={!a || !b} aria-label="Swap fighters" onClick={() => pair(b, a)}>
            <ArrowLeftRight size={20} />
          </button>

          <FighterSearch
            key={"b" + reset + b?.id}
            color="Blue"
            selected={b}
            other={a?.id}
            onSelect={(f) => {
              clear();
              setB(f?.id === a?.id ? null : f);
            }}
          />
        </div>

        <div className="actions">
          <button className="primary" disabled={!a || !b || a.id === b.id || busy} onClick={() => run()}>
            {busy ? "Calculating…" : "Predict fight"}
            <ArrowRight size={20} />
          </button>

          {a || b ? (
            <button className="quiet" onClick={() => pair(null, null)}>
              <RotateCcw size={15} />
              Reset
            </button>
          ) : (
            <button className="quiet" disabled={busy} onClick={() => run(true)}>
              Try Jones vs. Cormier <ChevronRight size={17} />
            </button>
          )}
        </div>

        {error && <p role="alert">{error}</p>}
      </div>

      {result && (
        <>
          <Result result={result} />
          <Explanation result={result} />
        </>
      )}

      {a && b && a.id !== b.id && <Comparison a={a} b={b} />}

      <p className="note">
        Hypothetical matchups include retired fighters and can cross weight classes. Estimates use recorded history
        through the snapshot date.
      </p>
    </>
  );
}
