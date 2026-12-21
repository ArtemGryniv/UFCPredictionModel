import { ChevronDown } from "lucide-react";
import type { Fighter, Stats } from "./api";
import { available, dateLabel, height, percent } from "./format";
import "./comparison.css";

type Row<Key extends string = string> = [Key, string, ((value: number) => string)?];
type Group = { title: string; note: string; rows: Row[] };

function decimal(value: number) {
  return value.toFixed(2);
}

function signed(value: number) {
  const rounded = Math.abs(value).toFixed(2);
  if (rounded === "0.00") return rounded;
  return (value < 0 ? "−" : "+") + rounded;
}

function points(value: number) {
  return signed(value * 100) + " pp";
}

function duration(value: number) {
  const seconds = Math.round(value);
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

const basics: Row<keyof Stats>[] = [
  ["age_years", "Age", (x) => String(Math.floor(x))],
  ["height_inches", "Height", height],
  ["reach_inches", "Reach", (x) => x + "″"],
  ["prior_fights", "Decisive fights"],
  ["prior_wins", "Wins"],
  ["prior_losses", "Losses"],
  ["prior_win_rate", "Win rate", percent],
  ["days_since_last_fight", "Days inactive"],
];

const groups: Group[] = [
  {
    title: "Striking",
    note: "The strike differential is the number of significant strikes landed minus those absorbed per minute.",
    rows: [
      ["sig_strikes_landed_per_min", "Significant strikes landed / min", decimal],
      ["sig_strikes_absorbed_per_min", "Significant strikes absorbed / min", decimal],
      ["sig_strike_differential", "Strike differential / min", signed],
      ["sig_strikes_attempted_per_min", "Significant strikes attempted / min", decimal],
      ["sig_strike_accuracy", "Striking accuracy", percent],
      ["sig_strike_defense", "Striking defense", percent],
      ["head_strike_accuracy", "Head strike accuracy", percent],
      ["knockdowns_per_15", "Knockdowns / 15 min", decimal],
      ["knockdowns_suffered_per_15", "Knockdowns suffered / 15 min", decimal],
    ],
  },
  {
    title: "Grappling",
    note: "Control differential compares time in control with time controlled, in percentage points (pp).",
    rows: [
      ["takedowns_per_15", "Takedowns / 15 min", decimal],
      ["takedown_attempts_per_15", "Takedown attempts / 15 min", decimal],
      ["takedown_accuracy", "Takedown accuracy", percent],
      ["takedown_defense", "Takedown defense", percent],
      ["control_fraction", "Time in control", percent],
      ["control_differential", "Control differential", points],
      ["submission_attempts_per_15", "Submission attempts / 15 min", decimal],
      ["reversals_per_15", "Reversals / 15 min", decimal],
    ],
  },
  {
    title: "Experience & form",
    note: "Win rates and streaks count decisive fights. Recent rates use fewer bouts if the fighter has a shorter history.",
    rows: [
      ["octagon_minutes", "Octagon minutes", (x) => x.toFixed(1)],
      ["fights_last_365_days", "Fights in past year"],
      ["win_streak", "Current win streak"],
      ["loss_streak", "Current loss streak"],
      ["last_3_win_rate", "Win rate · last 3", percent],
      ["last_5_win_rate", "Win rate · last 5", percent],
      ["last_3_sig_differential", "Strike differential / min · last 3", signed],
      ["last_3_takedown_defense", "Takedown defense · last 3", percent],
    ],
  },
  {
    title: "Finishing",
    note: "Each percentage uses all decisive fights as its denominator. Average duration includes all appearances.",
    rows: [
      ["finish_rate", "Wins by KO/TKO or submission", percent],
      ["ko_win_rate", "Wins by KO/TKO", percent],
      ["submission_win_rate", "Wins by submission", percent],
      ["ko_loss_rate", "Losses by KO/TKO", percent],
      ["submission_loss_rate", "Losses by submission", percent],
      ["avg_fight_seconds", "Average fight time", duration],
    ],
  },
  {
    title: "Opponent-adjusted performance",
    note: "Positive values mean better than expected against past opponents. Limited history pulls estimates toward zero. Rate differences use percentage points (pp).",
    rows: [
      ["adjusted_sig_strikes_landed_per_min", "Extra strikes landed / min", signed],
      ["adjusted_sig_strikes_absorbed_per_min", "Strikes avoided / min", signed],
      ["adjusted_sig_strike_accuracy", "Striking accuracy gain", points],
      ["adjusted_sig_strike_defense", "Striking defense gain", points],
      ["adjusted_knockdowns_per_15", "Extra knockdowns / 15 min", signed],
      ["adjusted_takedown_accuracy", "Takedown accuracy gain", points],
      ["adjusted_takedown_defense", "Takedown defense gain", points],
      ["adjusted_control_fraction", "Time in control gain", points],
    ],
  },
  {
    title: "Elo ratings",
    note: "Fighters start at 1,500. Ratings change with results and opponent strength.",
    rows: [
      ["elo_rating", "Fighter Elo", (x) => String(Math.round(x))],
      ["avg_opponent_elo", "Average opponent Elo", (x) => String(Math.round(x))],
    ],
  },
];

function display(value: number | null | undefined, format?: (x: number) => string) {
  return available(Number.isFinite(value) ? value! : null, format);
}

export function Comparison({ a, b }: { a: Fighter; b: Fighter }) {
  return (
    <section className="panel comparison">
      <h2>Tale of the tape</h2>

      <div className="stat names">
        <strong>{a.label}</strong>
        <span>Recorded UFC history</span>
        <strong>{b.label}</strong>
      </div>

      {(a.weight_class !== undefined || b.weight_class !== undefined) && (
        <div className="stat division-row">
          <div>
            <b>{a.weight_class ?? "Unknown"}</b>
            {a.weight_class_date && <small>{dateLabel(a.weight_class_date)}</small>}
          </div>
          <span>Last standard division</span>
          <div>
            <b>{b.weight_class ?? "Unknown"}</b>
            {b.weight_class_date && <small>{dateLabel(b.weight_class_date)}</small>}
          </div>
        </div>
      )}

      {basics.map(([key, label, fmt]) => {
        const x = a.stats[key];
        const y = b.stats[key];
        const max = Math.max(x ?? 0, y ?? 0, 1);

        return (
          <div className="stat" key={key}>
            <b>{display(x, fmt)}</b>
            <span>{label}</span>
            <b>{display(y, fmt)}</b>
            {x !== null && y !== null && x >= 0 && y >= 0 && Number.isFinite(max) && (
              <div className="bars" aria-hidden="true">
                <i style={{ width: (50 * x) / max + "%" }} />
                <i style={{ width: (50 * y) / max + "%" }} />
              </div>
            )}
          </div>
        );
      })}
      <small>— indicates unavailable data. Records count decisive outcomes only.</small>

      {groups.map(({ title, note, rows }) => {
        const present = rows.some(([key]) => a.performance?.[key] !== undefined || b.performance?.[key] !== undefined);
        if (!present) return null;

        return (
          <details key={title}>
            <summary>
              {title}
              <ChevronDown size={20} aria-hidden="true" />
            </summary>

            <small>{note}</small>
            <table aria-label={title}>
              <thead>
                <tr>
                  <th scope="col">{a.label}</th>
                  <th scope="col">Statistic</th>
                  <th scope="col">{b.label}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(([key, label, fmt]) => (
                  <tr key={key}>
                    <td>{display(a.performance?.[key], fmt)}</td>
                    <th scope="row">{label}</th>
                    <td>{display(b.performance?.[key], fmt)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        );
      })}
    </section>
  );
}
