"""Time-weighted pre-fight rates and regularized annual slopes."""
import numpy as np
import pandas as pd

from training.data import HOLDOUT_START
from training.performance import KEYS, validate_measurements
from training.smoothing import DEFAULT_STRENGTHS


HALF_LIVES = (1, 3)
TREND_HALF_LIFE = 3
UNITS = {
    "prior_win_rate": "fights",
    "sig_strike_differential": "seconds",
    "sig_strike_accuracy": "strike_attempts",
    "sig_strike_defense": "strike_attempts",
    "knockdowns_per_15": "seconds",
    "takedown_accuracy": "takedown_attempts",
    "takedown_defense": "takedown_attempts",
    "control_differential": "seconds",
    "submission_attempts_per_15": "seconds",
}
TRENDS = tuple("trend_" + name for name in UNITS)


def daily_measurements(bouts):
    rows = bouts.copy()
    rows["as_of_date"] = pd.to_datetime(rows.event_date).dt.normalize()
    if rows.empty or rows[KEYS + ["bout_id"]].isna().any().any():
        raise ValueError("Missing fighter, date or bout.")
    if rows.duplicated(["fighter_id", "bout_id"]).any():
        raise ValueError("Duplicate appearance.")
    if (rows.as_of_date >= pd.Timestamp(HOLDOUT_START)).any():
        raise ValueError("Holdout data cannot enter recency features.")
    validate_measurements(rows)
    if not rows.result.isin(["WIN", "LOSS", "NO_CONTEST", "DRAW"]).all():
        raise ValueError("Unknown bout outcome.")

    landed = rows.sig_strikes_landed
    absorbed = rows.sig_strikes_absorbed
    seconds = rows.stats_seconds
    measures = {
        "prior_win_rate": (rows.result.eq("WIN"), rows.result.isin(["WIN", "LOSS"])),
        "sig_strike_differential": (60 * (landed - absorbed), seconds),
        "sig_strike_accuracy": (landed, rows.sig_strikes_attempted),
        "sig_strike_defense": (rows.sig_strikes_faced - absorbed, rows.sig_strikes_faced),
        "knockdowns_per_15": (900 * rows.knockdowns, seconds),
        "takedown_accuracy": (rows.takedowns_landed, rows.takedowns_attempted),
        "takedown_defense": (rows.takedowns_faced - rows.takedowns_conceded, rows.takedowns_faced),
        "control_differential": (rows.control_seconds - rows.opponent_control_seconds, rows.control_measured_seconds),
        "submission_attempts_per_15": (900 * rows.submission_attempts, seconds),
    }
    daily = rows[KEYS].copy()
    for name, (count, exposure) in measures.items():
        daily[name] = count.astype(float).fillna(0)
        daily[name + "_support"] = exposure.astype(float).fillna(0)
    return daily.groupby(KEYS, sort=True).sum()


def previous(frame):
    totals = frame.groupby(level="fighter_id").cumsum()
    return totals.groupby(level="fighter_id").shift(fill_value=0)


def build_recency_history(bouts):
    daily = daily_measurements(bouts)
    dates = daily.index.get_level_values("as_of_date")
    time = (dates - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.25
    counts = daily[list(UNITS)]
    exposure = daily[[name + "_support" for name in UNITS]].copy()
    exposure.columns = counts.columns
    strength = pd.Series({name: 2 * DEFAULT_STRENGTHS[unit] for name, unit in UNITS.items()})
    result = pd.DataFrame(index=daily.index)

    for years in HALF_LIVES:
        # Factoring 2**((past - today) / years) permits a single cumulative pass.
        factor = np.exp2(time / years)

        def weighted(frame):
            return previous(frame.mul(factor, axis=0)).div(factor, axis=0)

        n = weighted(counts)
        d = weighted(exposure)
        # Retain weighted counts until fold-local career estimates are available.
        result = result.join(n.add_prefix(f"count_{years}_")).join(d.add_prefix(f"support_{years}_"))
        if years == TREND_HALF_LIFE:
            dt = weighted(exposure.mul(time, axis=0))
            mean_time = dt.div(d.where(d > 0)).fillna(0)
            variance = weighted(exposure.mul(time**2, axis=0)) - dt * mean_time
            covariance = weighted(counts.mul(time, axis=0)) - n * mean_time
            slope = covariance / (variance.clip(lower=0) + strength)
            enough = previous(exposure.gt(0).astype(int)) >= 2
            result = result.join(slope.where(enough, 0).add_prefix("trend_"))

    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite recency history.")
    return result.reset_index()


def blend_rates(snapshots):
    """Shrink recent performance toward each fighter's smoothed career estimate."""
    recent = {}
    for years in HALF_LIVES:
        for name, unit in UNITS.items():
            count = snapshots[f"count_{years}_{name}"]
            support = snapshots[f"support_{years}_{name}"]
            career = snapshots["smoothed_" + name]
            strength = 2 * DEFAULT_STRENGTHS[unit]
            recent[f"recent_{years}_{name}"] = (count + strength * career) / (support + strength)
    return pd.concat([snapshots, pd.DataFrame(recent, index=snapshots.index)], axis=1)
