"""Assemble the writable v2 snapshot fields from pre-day fighter histories."""
from datetime import timedelta

import pandas as pd

from database.models import EXPANDED_VERSION
from database.queries import get_fighter_profiles
from features import snapshot_stats
from training.aggregation import build_fighter_bout_stats
from training.elo import build_elo_history
from training.form import build_form_history
from training.performance import KEYS, build_performance_history


def combined_history(bouts, cutoff):
    """Fail if any builder drops, adds or duplicates a fighter-date."""
    history = build_performance_history(bouts, as_of=cutoff)
    expected = bouts[["fighter_id", "event_date"]].drop_duplicates()
    latest = expected[["fighter_id"]].drop_duplicates().assign(event_date=cutoff)
    expected = pd.concat([expected, latest]).rename(columns={"event_date": "as_of_date"})
    expected_keys = pd.MultiIndex.from_frame(expected[KEYS])

    for build in (build_form_history, build_elo_history):
        other = build(bouts, as_of=cutoff)
        history = history.merge(other, on=KEYS, how="outer", validate="one_to_one")

    actual = pd.MultiIndex.from_frame(history[KEYS])
    if history.isna().any().any() or not expected_keys.symmetric_difference(actual).empty:
        raise ValueError("Incomplete or inconsistent expanded snapshot history.")
    return history.sort_values(KEYS, ignore_index=True)


def generate_expanded_snapshots(profiles, fighter_bout_stats, *, as_of=None):
    """Return one row per fighter-day plus one cutoff row per fighter already seen."""
    bouts = fighter_bout_stats.copy()
    bouts["event_date"] = pd.to_datetime(bouts["event_date"]).dt.normalize()
    if bouts["event_date"].isna().any():
        raise ValueError("History contains missing dates.")

    if as_of is None:
        cutoff = bouts["event_date"].max() + pd.Timedelta(days=1)
    else:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Invalid cutoff date.")
        cutoff = cutoff.normalize()
        bouts = bouts.loc[bouts["event_date"] < cutoff]

    if bouts.empty:
        raise ValueError("No bouts available before the cutoff.")
    if not profiles["FIGHTER_KEY"].is_unique:
        raise ValueError("Duplicate fighter profile.")
    profiles_by_id = profiles.set_index("FIGHTER_KEY").to_dict("index")
    if not set(bouts["fighter_id"]).issubset(profiles_by_id):
        raise ValueError("Missing fighter profile for a recorded appearance.")

    history = combined_history(bouts, cutoff)
    history["previous"] = history.groupby("fighter_id")["as_of_date"].shift()
    rows = []
    for row in history.to_dict("records"):
        day = row["as_of_date"]
        previous = row.pop("previous")
        fights = row["prior_fights"]
        wins = row["prior_wins"]

        # Reuse the v1 measurement, eligibility and missing-data conventions.
        record = {
            "PRIOR_UFC_FIGHTS": fights,
            "PRIOR_UFC_WINS": wins,
            "PRIOR_UFC_LOSSES": row["prior_losses"],
            "PRIOR_UFC_WIN_RATE": wins / fights if fights else None,
            "DAYS_SINCE_LAST_FIGHT": (day - previous).days if pd.notna(previous) else None,
        }
        stats, flags = snapshot_stats(profiles_by_id[row["fighter_id"]], record, day)
        rows.append({
            **row,
            **stats,
            "as_of_date": day.date(),
            "data_through": day.date() - timedelta(days=1),
            "last_fight_date": previous.date() if pd.notna(previous) else None,
            "feature_version": EXPANDED_VERSION,
            "prediction_eligible": fights > 0,
            "data_quality_flags": flags,
        })

    # Nullable dtypes serialize to SQL-compatible None via to_dict("records").
    snapshots = pd.DataFrame(rows)
    return snapshots.astype({
        "age_years": "Float64",
        "height_inches": "Float64",
        "reach_inches": "Float64",
        "prior_win_rate": "Float64",
        "days_since_last_fight": "Int64",
    })


def build_expanded_snapshots(connection, *, as_of=None):
    """Read profiles and aggregate rounds within the caller's transaction."""
    profiles = get_fighter_profiles(connection)
    bouts = build_fighter_bout_stats(connection)
    return generate_expanded_snapshots(profiles, bouts, as_of=as_of)
