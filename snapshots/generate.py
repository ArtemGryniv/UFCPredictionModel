"""Build fight-day and latest snapshots in one chronological pass."""
from datetime import timedelta

import pandas as pd

from features import FEATURE_VERSION, build_daily_history, snapshot_stats


def generate_snapshots(profiles, appearances):
    if appearances.empty:
        raise ValueError("No bouts available. Run the historical import first.")
    if appearances["DATE"].isna().any():
        raise ValueError("History contains missing dates.")
    if not profiles["FIGHTER_KEY"].is_unique:
        raise ValueError("Duplicate database fighter ID.")
    if set(profiles["FIGHTER_KEY"]) != set(appearances["FIGHTER_KEY"]):
        raise ValueError("Snapshot profiles and appearances must cover the same fighters.")

    # Adding a date with zero results includes the last recorded fights in
    # each fighter's latest totals without changing any earlier snapshot.
    cutoff = appearances["DATE"].max() + pd.Timedelta(days=1)
    placeholders = pd.DataFrame({
        "FIGHTER_KEY": profiles["FIGHTER_KEY"],
        "DATE": cutoff,
        "WIN": 0,
        "DECISIVE": 0,
    })
    history = build_daily_history(pd.concat([appearances, placeholders], ignore_index=True))
    profiles_by_id = profiles.set_index("FIGHTER_KEY").to_dict("index")

    historical = []
    latest = []
    for row in history.to_dict("records"):
        fighter_id = row["FIGHTER_KEY"]
        as_of = row["DATE"]
        previous = row["PREVIOUS_UFC_FIGHT_DATE"]
        stats, flags = snapshot_stats(profiles_by_id[fighter_id], row, as_of)

        if stats["days_since_last_fight"] is not None:
            stats["days_since_last_fight"] = int(stats["days_since_last_fight"])

        snapshot = {
            "fighter_id": fighter_id,
            "as_of_date": as_of.date(),
            "feature_version": FEATURE_VERSION,
            "data_through": as_of.date() - timedelta(days=1),
            "last_fight_date": previous.date() if pd.notna(previous) else None,
            "prediction_eligible": stats["prior_fights"] > 0,
            "data_quality_flags": flags,
            **stats,
        }
        if as_of == cutoff:
            latest.append(snapshot)
        else:
            historical.append(snapshot)

    return historical, latest
