"""Pre-fight career totals and unsmoothed significant striking and grappling rates."""
import pandas as pd


KEYS = ["fighter_id", "as_of_date"]
STRIKING = [
    "sig_strikes_landed", "sig_strikes_attempted",
    "sig_strikes_absorbed", "sig_strikes_faced",
    "head_landed", "head_attempted", "knockdowns", "knockdowns_suffered",
]
GRAPPLING = [
    "takedowns_landed", "takedowns_attempted", "takedowns_conceded", "takedowns_faced",
    "submission_attempts", "reversals",
]
CONTROL = ["control_seconds", "opponent_control_seconds"]
EXPOSURE = ["fight_seconds", "stats_seconds", "control_measured_seconds"]
TOTALS = ["prior_appearances", *EXPOSURE, *STRIKING, *GRAPPLING, *CONTROL]


def validate_measurements(bouts):
    if bouts[EXPOSURE].isna().any().any() or (bouts[EXPOSURE] < 0).any().any():
        raise ValueError("Missing or negative exposure time.")
    if (bouts["stats_seconds"] > bouts["fight_seconds"]).any():
        raise ValueError("Measured statistics exceed fight duration.")
    if (bouts["control_measured_seconds"] > bouts["stats_seconds"]).any():
        raise ValueError("Control exposure exceeds measured time.")

    for fields, clock in [(STRIKING + GRAPPLING, "stats_seconds"), (CONTROL, "control_measured_seconds")]:
        measured = bouts[clock] > 0
        if bouts.loc[measured, fields].isna().any().any():
            raise ValueError(f"Missing counts with positive {clock}.")
        if bouts.loc[~measured, fields].fillna(0).ne(0).any().any():
            raise ValueError(f"Nonzero counts without {clock}.")


def build_performance_history(fighter_bout_stats, *, as_of=None):
    """Return one row per fighter and fight day, optionally adding a final cutoff.

    All appearances count toward elapsed time. Only paired measurements
    contribute to performance totals. Zero exposure indicates missing history.
    """
    fields = ["fighter_id", "bout_id", "event_date", *EXPOSURE, *STRIKING, *GRAPPLING, *CONTROL]
    bouts = fighter_bout_stats[fields].copy()
    if bouts[["fighter_id", "bout_id", "event_date"]].isna().any().any():
        raise ValueError("Each appearance needs a fighter, bout and date.")
    if bouts.duplicated(["fighter_id", "bout_id"]).any():
        raise ValueError("Duplicate fighter-bout appearance.")

    bouts["as_of_date"] = pd.to_datetime(bouts["event_date"]).dt.normalize()
    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize()
        if pd.isna(cutoff):
            raise ValueError("Invalid cutoff date.")
        bouts = bouts.loc[bouts["as_of_date"] < cutoff].copy()

    validate_measurements(bouts)
    bouts["prior_appearances"] = 1
    bouts[TOTALS] = bouts[TOTALS].fillna(0).astype("int64")

    # Collapse same-day appearances before shifting so neither fight can see the other.
    daily = bouts.groupby(KEYS, sort=True)[TOTALS].sum().reset_index()
    if as_of is not None and not daily.empty:
        final = daily[["fighter_id"]].drop_duplicates().copy()
        final["as_of_date"] = cutoff
        final[TOTALS] = 0
        daily = pd.concat([daily, final], ignore_index=True).sort_values(KEYS, ignore_index=True)

    cumulative = daily.groupby("fighter_id")[TOTALS].cumsum()
    history = daily[KEYS].copy()
    history[TOTALS] = cumulative - daily[TOTALS]
    return history


def performance_rates(history):
    """Preview the 17 raw rates in memory. Persist only totals in v2 snapshots."""
    rates = history[KEYS].copy()

    def denominator(field):
        values = history[field].astype("float64")
        return values.where(values > 0)

    seconds = denominator("stats_seconds")
    control_time = denominator("control_measured_seconds")
    landed = history["sig_strikes_landed"]
    absorbed = history["sig_strikes_absorbed"]

    rates["sig_strikes_landed_per_min"] = 60 * landed / seconds
    rates["sig_strikes_absorbed_per_min"] = 60 * absorbed / seconds
    rates["sig_strike_differential"] = 60 * (landed - absorbed) / seconds
    rates["sig_strike_accuracy"] = landed / denominator("sig_strikes_attempted")
    rates["sig_strike_defense"] = 1 - absorbed / denominator("sig_strikes_faced")
    rates["knockdowns_per_15"] = 900 * history["knockdowns"] / seconds
    rates["knockdowns_suffered_per_15"] = 900 * history["knockdowns_suffered"] / seconds
    rates["sig_strikes_attempted_per_min"] = 60 * history["sig_strikes_attempted"] / seconds
    rates["head_strike_accuracy"] = history["head_landed"] / denominator("head_attempted")

    rates["takedowns_per_15"] = 900 * history["takedowns_landed"] / seconds
    rates["takedown_attempts_per_15"] = 900 * history["takedowns_attempted"] / seconds
    rates["takedown_accuracy"] = history["takedowns_landed"] / denominator("takedowns_attempted")
    rates["takedown_defense"] = 1 - history["takedowns_conceded"] / denominator("takedowns_faced")
    rates["control_fraction"] = history["control_seconds"] / control_time
    rates["control_differential"] = (
        history["control_seconds"] - history["opponent_control_seconds"]
    ) / control_time
    rates["submission_attempts_per_15"] = 900 * history["submission_attempts"] / seconds
    rates["reversals_per_15"] = 900 * history["reversals"] / seconds
    return rates
