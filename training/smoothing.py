"""Shrink individual pre-fight rates toward training-only population rates."""
import math

import numpy as np
import pandas as pd

from training.data import HOLDOUT_START
from training.performance import KEYS


# Experimental pseudo-exposures, to be tuned on development folds.
DEFAULT_STRENGTHS = {
    "fights": 2,
    "seconds": 600,
    "strike_attempts": 50,
    "takedown_attempts": 5,
}


def rate_inputs(rows):
    """Yield output name, scaled numerator, exposure and strength unit."""
    fights = rows["prior_fights"]
    seconds = rows["stats_seconds"]
    landed = rows["sig_strikes_landed"]
    absorbed = rows["sig_strikes_absorbed"]
    attempts = rows["sig_strikes_attempted"]
    faced = rows["sig_strikes_faced"]

    yield "prior_win_rate", rows["prior_wins"], fights, "fights"
    yield "sig_strikes_landed_per_min", 60 * landed, seconds, "seconds"
    yield "sig_strikes_absorbed_per_min", 60 * absorbed, seconds, "seconds"
    yield "sig_strike_differential", 60 * (landed - absorbed), seconds, "seconds"
    yield "sig_strike_accuracy", landed, attempts, "strike_attempts"
    yield "sig_strike_defense", faced - absorbed, faced, "strike_attempts"
    yield "knockdowns_per_15", 900 * rows["knockdowns"], seconds, "seconds"
    yield "knockdowns_suffered_per_15", 900 * rows["knockdowns_suffered"], seconds, "seconds"
    yield "sig_strikes_attempted_per_min", 60 * attempts, seconds, "seconds"
    yield "head_strike_accuracy", rows["head_landed"], rows["head_attempted"], "strike_attempts"

    takedowns = rows["takedowns_landed"]
    attempted = rows["takedowns_attempted"]
    faced = rows["takedowns_faced"]
    defended = faced - rows["takedowns_conceded"]
    control = rows["control_seconds"]
    measured = rows["control_measured_seconds"]

    yield "takedowns_per_15", 900 * takedowns, seconds, "seconds"
    yield "takedown_attempts_per_15", 900 * attempted, seconds, "seconds"
    yield "takedown_accuracy", takedowns, attempted, "takedown_attempts"
    yield "takedown_defense", defended, faced, "takedown_attempts"
    yield "control_fraction", control, measured, "seconds"
    yield "control_differential", control - rows["opponent_control_seconds"], measured, "seconds"
    yield "submission_attempts_per_15", 900 * rows["submission_attempts"], seconds, "seconds"
    yield "reversals_per_15", 900 * rows["reversals"], seconds, "seconds"

    recent_diff = rows["last_3_sig_landed"] - rows["last_3_sig_absorbed"]
    recent_faced = rows["last_3_takedowns_faced"]
    recent_defended = recent_faced - rows["last_3_takedowns_conceded"]
    yield "last_3_win_rate", rows["last_3_wins"], fights.clip(upper=3), "fights"
    yield "last_5_win_rate", rows["last_5_wins"], fights.clip(upper=5), "fights"
    yield "last_3_sig_differential", 60 * recent_diff, rows["last_3_stats_seconds"], "seconds"
    yield "last_3_takedown_defense", recent_defended, recent_faced, "takedown_attempts"

    yield "ko_win_rate", rows["ko_wins"], fights, "fights"
    yield "submission_win_rate", rows["submission_wins"], fights, "fights"
    yield "finish_rate", rows["ko_wins"] + rows["submission_wins"], fights, "fights"
    yield "ko_loss_rate", rows["ko_losses"], fights, "fights"
    yield "submission_loss_rate", rows["submission_losses"], fights, "fights"
    yield "avg_fight_seconds", rows["fight_seconds"], rows["prior_appearances"], "fights"


def measurements(rows):
    numerators = {}
    exposures = {}
    units = {}
    for name, count, exposure, unit in rate_inputs(rows):
        numerators[name] = count
        exposures[name] = exposure
        units[name] = unit

    counts = pd.DataFrame(numerators, dtype=float)
    totals = pd.DataFrame(exposures, dtype=float)
    infinite = np.isinf(totals).any(axis=None) or np.isinf(counts).any(axis=None)
    if infinite or (totals < 0).any(axis=None):
        raise ValueError("Counts must be finite and exposures nonnegative when measured.")
    if (totals.eq(0) & counts.fillna(0).ne(0)).any(axis=None):
        raise ValueError("Nonzero count without exposure.")
    return counts, totals, units


def population_totals(values, rows):
    # Replace each fighter's previous contribution, avoiding double counting
    # cumulative careers or overlapping windows. Snapshots already exclude today.
    previous = values.groupby(rows["fighter_id"]).shift(fill_value=0)
    changes = values - previous
    return changes.groupby(rows["as_of_date"]).sum().cumsum()


class RateSmoother:
    """Fit once per fold before mirroring matchups. Leave Elo and raw fields intact."""

    def __init__(self, **strengths):
        unknown = strengths.keys() - DEFAULT_STRENGTHS.keys()
        if unknown:
            raise ValueError(f"Unknown smoothing units: {sorted(unknown)}")
        self.strengths = DEFAULT_STRENGTHS | strengths
        for value in self.strengths.values():
            if not math.isfinite(value) or value < 0:
                raise ValueError("Strengths must be finite and nonnegative.")

    def fit(self, history, *, cutoff):
        """Use only pre-fight training rows strictly before the validation cutoff."""
        end = pd.Timestamp(cutoff)
        if pd.isna(end) or end > pd.Timestamp(HOLDOUT_START):
            raise ValueError("Specify a training cutoff no later than the holdout start.")

        end = end.normalize()
        rows = history.copy()
        rows["as_of_date"] = pd.to_datetime(rows["as_of_date"]).dt.normalize()
        if rows.empty or rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
            raise ValueError("Expected unique training fighter-date snapshots.")
        if (rows["as_of_date"] >= end).any():
            raise ValueError("Training snapshots must precede the cutoff.")

        rows = rows.sort_values(KEYS, ignore_index=True)
        counts, totals, _ = measurements(rows)
        measured = counts.notna() & totals.gt(0)
        successes = population_totals(counts.where(measured, 0), rows)
        exposures = population_totals(totals.where(measured, 0), rows)
        self.priors_ = successes / exposures.where(exposures > 0)
        return self

    def transform(self, history):
        """Append smoothed rates. Validation and inference use frozen training priors."""
        if not hasattr(self, "priors_"):
            raise ValueError("Call fit before transform.")

        dates = pd.to_datetime(history["as_of_date"]).dt.normalize()
        if dates.isna().any():
            raise ValueError("A snapshot date is required.")
        priors = self.priors_.reindex(dates, method="ffill")
        priors.index = history.index

        counts, totals, units = measurements(history)
        strengths = pd.Series(units).map(self.strengths)
        # With no population evidence, return the observed rate or leave it missing.
        weights = priors.notna().mul(strengths)
        denominator = totals + weights
        numerator = counts.mask(totals.eq(0), 0) + priors.fillna(0) * weights
        rates = numerator / denominator.where(denominator > 0)

        result = history.copy()
        for name in rates:
            result[f"smoothed_{name}"] = rates[name]
        return result
