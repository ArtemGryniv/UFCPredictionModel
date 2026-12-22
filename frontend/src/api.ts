export type Summary = {
  id: string;
  label: string;
  prediction_eligible: boolean;
  data_quality_flags: string[];
};

export type Stats = {
  age_years: number | null;
  height_inches: number | null;
  reach_inches: number | null;
  prior_fights: number;
  prior_wins: number;
  prior_losses: number;
  prior_win_rate: number | null;
  days_since_last_fight: number | null;
};

export type Fighter = Summary & {
  stats: Stats;
  weight_class?: string | null;
  weight_class_date?: string | null;
  performance?: Record<string, number | null> | null;
  last_fight_date: string | null;
};

export type Coverage = {
  data_through: string;
  feature_as_of: string;
  model_version: string;
};

export type Contribution = {
  feature: string;
  label: string;
  log_odds: number;
  imputed: boolean;
};

export type WeightAdjustment = {
  applied: boolean;
  reason: "applied" | "below_threshold" | "unknown" | "incompatible" | "boundary";
  division_gap: number | null;
  log_odds_shift: number;
  strength: number;
  threshold: number;
};

export type Prediction = Coverage & {
  model_fighter_a_probability?: number;
  model_fighter_b_probability?: number;
  weight_adjustment?: WeightAdjustment | null;
  fighter_a: Fighter;
  fighter_b: Fighter;
  fighter_a_probability: number;
  fighter_b_probability: number;
  explanation?: {
    intercept: number;
    contributions: Contribution[];
  } | null;
};

type Period = { start: string; end: string; distinct_fights: number };
export type Metrics = Coverage & {
  feature_order: string[];
  split: { train: Period; test: Period };
  evaluation: {
    accuracy: number;
    log_loss: number;
    brier_score: number;
    roc_auc: number;
    evaluation_rows: number;
    neutral_baseline: { accuracy: number };
    win_rate_heuristic: { accuracy: number };
    win_rate_only_logistic_regression: { accuracy: number };
    calibration: { mean_prediction: number; observed_win_rate: number }[];
  };
};

async function request<T>(
  path: string,
  signal: AbortSignal,
  body?: object,
): Promise<T> {
  const response = await fetch("/api/v1" + path, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(12000)]),
    ...(body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {}),
  }).catch(() => null);

  const data = await response?.json().catch(() => null);
  if (!response?.ok || !data)
    throw new Error(
      data?.detail?.message || "API unavailable. Check that FastAPI is running and try again.",
    );

  return data;
}

export const api = {
  health: (s: AbortSignal) => request<Coverage>("/health", s),

  search: (q: string, s: AbortSignal) =>
    request<{ items: Summary[] }>("/fighters?query=" + encodeURIComponent(q), s),

  fighter: async (id: string, s: AbortSignal) =>
    (await request<{ fighter: Fighter }>("/fighters/" + id, s)).fighter,

  predict: (a: string, b: string, s: AbortSignal) =>
    request<Prediction>("/predictions", s, {fighter_a_id: a, fighter_b_id: b,}),
  
  metrics: (s: AbortSignal) => request<Metrics>("/models/current", s),
};
