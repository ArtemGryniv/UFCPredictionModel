import type { Prediction } from "./api";
import { winProbability } from "./format";
import "./weight.css";

export function WeightNotice({ result }: { result: Prediction }) {
  const rule = result.weight_adjustment;
  if (!rule || rule.reason === "below_threshold") return null;

  if (!rule.applied || rule.division_gap === null) {
    return (
      <aside className="weight-notice">
        <strong>No weight adjustment</strong>
        <p>
          {rule.reason === "incompatible"
            ? "These fighters compete on different division ladders. This matchup falls outside the model’s usual comparisons."
            : rule.reason === "unknown"
              ? "A standard division is unavailable for one or both fighters. The estimate may miss a size mismatch."
              : "The original probability is already at its limit."}
        </p>
      </aside>
    );
  }

  const heavier = rule.division_gap > 0 ? result.fighter_a : result.fighter_b;
  const originalA = result.model_fighter_a_probability;
  const originalB = result.model_fighter_b_probability;

  return (
    <aside className="weight-notice" aria-label="Manual weight adjustment">
      <strong>{Math.abs(rule.division_gap)} divisions apart</strong>
      <p>
        {result.fighter_a.weight_class} vs. {result.fighter_b.weight_class}. A manual rule favors{" "}
        {heavier.label} based on the last recorded standard divisions. Actual fight weights may differ.
      </p>
      {originalA != null && originalB != null && (
        <div className="original-odds">
          <span>{result.fighter_a.label} <b>{winProbability(originalA)}</b></span>
          <span>Original model</span>
          <span>{result.fighter_b.label} <b>{winProbability(originalB)}</b></span>
        </div>
      )}
      <small>Few comparable fights exist. The adjustment is an assumption and has no validated accuracy.</small>
    </aside>
  );
}
