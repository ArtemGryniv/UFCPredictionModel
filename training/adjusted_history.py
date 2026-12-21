"""Opponent-relative performance, measured strictly before each fight day."""
import numpy as np
import pandas as pd

from training.adjusted_grappling import GRAPPLING
from training.adjusted_striking import STRIKING
from training.data import HOLDOUT_START
from training.performance import KEYS, validate_measurements
from training.smoothing import DEFAULT_STRENGTHS


SPECS = {**STRIKING, **GRAPPLING}


def population_rates(bouts, numerator, denominator):
    """Count each appearance once. No same-day results enter the population."""
    daily = bouts.groupby("as_of_date")[[numerator, denominator]].sum()
    prior = daily.cumsum().shift(fill_value=0)
    rates = prior[numerator] / prior[denominator].where(prior[denominator] > 0)
    return bouts.as_of_date.map(rates).astype(float)


def build_adjusted_history(bouts, history, *, as_of=None):
    """Stay development-only by default. An explicit cutoff also adds current rows."""
    rows = bouts.copy().reset_index(drop=True)
    rows["as_of_date"] = pd.to_datetime(rows.event_date).dt.normalize()
    if rows.empty or rows[KEYS + ["opponent_id", "bout_id"]].isna().any().any():
        raise ValueError("Missing fighter, date or opponent.")
    if as_of is None and (rows.as_of_date >= pd.Timestamp(HOLDOUT_START)).any():
        raise ValueError("Holdout bouts cannot enter adjusted history.")
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        if pd.isna(cutoff) or (rows.as_of_date >= cutoff).any():
            raise ValueError("All supplied bouts must precede the explicit cutoff.")
    if rows.duplicated(["bout_id", "fighter_id"]).any() or history.duplicated(KEYS).any():
        raise ValueError("Duplicate appearance or snapshot.")
    validate_measurements(rows)
    partners = rows.set_index(["bout_id", "fighter_id"])
    other = partners.reindex(pd.MultiIndex.from_arrays([rows.bout_id, rows.opponent_id]))
    if (rows.fighter_id == rows.opponent_id).any() or not np.array_equal(other.opponent_id, rows.fighter_id):
        raise ValueError("Missing or inconsistent opponent.")
    if not np.array_equal(other.as_of_date, rows.as_of_date):
        raise ValueError("Inconsistent bout date.")

    # Snapshot totals are already shifted. Look up the opponent on this exact day.
    keys = pd.MultiIndex.from_arrays([rows.opponent_id, rows.as_of_date])
    snapshots = history.set_index(KEYS)
    if not keys.isin(snapshots.index).all():
        raise ValueError("Missing pre-fight opponent snapshot.")
    opponent = snapshots.reindex(keys).reset_index(drop=True)
    if "data_through" in opponent and (opponent.data_through >= rows.as_of_date).any():
        raise ValueError("Opponent snapshot includes current or later results.")

    totals = rows[KEYS].copy()
    strengths = {}
    for name, spec in SPECS.items():
        actual, exposure, allowed, support, scale, sign, unit = spec
        strength = 2 * DEFAULT_STRENGTHS[unit]
        strengths[name] = strength
        prior = population_rates(rows, allowed, support)
        weight = prior.notna() * strength
        denominator = opponent[support].astype(float) + weight
        expected = (opponent[allowed].astype(float) + prior.fillna(0) * weight) / denominator.where(denominator > 0)

        # Keep residuals in counts so a short fight or one attempt cannot dominate.
        amount = rows[exposure].astype(float)
        measured = amount.gt(0) & expected.notna()
        residual = rows[actual].astype(float) - expected * amount
        totals[name] = sign * scale * residual.where(measured, 0)
        totals[name + "_support"] = amount.where(measured, 0)

    if as_of is not None:
        # Shift through a final empty day to include each fighter's last performance.
        final = totals[["fighter_id"]].drop_duplicates().assign(as_of_date=cutoff)
        totals = pd.concat([totals, final], ignore_index=True)
    daily = totals.groupby(KEYS, sort=True).sum()
    cumulative = daily.groupby(level="fighter_id").cumsum()
    earlier = cumulative.groupby(level="fighter_id").shift(fill_value=0)
    adjusted = pd.DataFrame(index=earlier.index)
    for name, strength in strengths.items():
        adjusted["adjusted_" + name] = earlier[name] / (earlier[name + "_support"] + strength)
    if not np.isfinite(adjusted.to_numpy()).all():
        raise ValueError("Invalid adjusted history.")
    return adjusted.reset_index()
