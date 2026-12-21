import type { Prediction } from "./api";
import "./explanation.css";

export function Explanation({ result }: { result: Prediction }) {
  if (!result.explanation) return null;

  const adjustment = result.weight_adjustment;
  const { contributions } = result.explanation;
  const ranked = contributions
    .filter((item) => !item.imputed && Math.abs(item.log_odds) >= 0.0005)
    .sort((a, b) => Math.abs(b.log_odds) - Math.abs(a.log_odds));

  const strongest = Math.abs(ranked[0]?.log_odds ?? 0);
  const sides = [
    { fighter: result.fighter_a, direction: 1, sign: "+" },
    { fighter: result.fighter_b, direction: -1, sign: "−" },
  ];

  return (
    <section className="panel explanation" aria-label="Prediction factors">
      <h2>What shaped the prediction</h2>
      <p>Longer bars show a stronger influence on the model’s estimate.</p>
      {adjustment?.applied && (
        <p className="manual-factor">
          These factors explain the original prediction. The separate weight adjustment adds{" "}
          {adjustment.log_odds_shift > 0 ? "+" : ""}{adjustment.log_odds_shift.toFixed(2)} to{" "}
          {result.fighter_a.label}’s log odds.
        </p>
      )}

      <div className="factor-grid">
        {sides.map(({ fighter, direction, sign }) => {
          const top = ranked.filter((item) => item.log_odds * direction > 0).slice(0, 3);

          return (
            <div key={fighter.id} className="factor-side">
              <h3>Favors {fighter.label}</h3>

              <ol>
                {top.map(({ feature, label, log_odds }) => (
                  <li key={feature}>
                    <span>{label}</span>
                    <b>{sign}{Math.abs(log_odds).toFixed(3)}</b>
                    <div className="factor-meter" aria-hidden="true">
                      <div style={{ width: (100 * Math.abs(log_odds)) / strongest + "%" }} />
                    </div>
                  </li>
                ))}
              </ol>
              {!top.length && <p>No sizable factors on this side.</p>}
            </div>
          );
        })}
      </div>

      <details>
        <summary>How to read these numbers</summary>
        <p>
          These are contributions to the model’s log odds. Positive values favor {result.fighter_a.label},
          and negative values favor {result.fighter_b.label}. A value of +0.100 doesn’t mean a 10 percentage
          point change in win probability.
        </p>
        <p>
          Each side shows up to three of its strongest factors. The model combines all {contributions.length} inputs
          with its starting score to estimate win probability.
          {contributions.some((item) => item.imputed) &&
            " The model filled missing differences with training medians. Those inputs are omitted here."}
        </p>
      </details>
    </section>
  );
}
