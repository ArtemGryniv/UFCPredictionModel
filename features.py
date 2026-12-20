"""
Historical feature definitions shared by dataset preparation and serving
Produce DF with one row per fighter per fight date of their record and activity before that date
"""

import pandas as pd


FEATURE_VERSION = "phase1-six-differences-v1"


def build_daily_history(fighter_appearances):
    fighter_daily_history = (
        fighter_appearances
        .groupby(
            ["FIGHTER_KEY", "DATE"],
            as_index=False
        )
        .agg(
            DECISIVE_FIGHTS_TODAY=("DECISIVE", "sum"),
            WINS_TODAY=("WIN", "sum")
        )
        .sort_values(["FIGHTER_KEY", "DATE"])
        .reset_index(drop=True)
    )


    ### Calculate record BEFORE the current date ###

    fighter_daily_history["PRIOR_UFC_FIGHTS"] = (
        fighter_daily_history.groupby("FIGHTER_KEY")["DECISIVE_FIGHTS_TODAY"].cumsum() - fighter_daily_history["DECISIVE_FIGHTS_TODAY"]
    )

    fighter_daily_history["PRIOR_UFC_WINS"] = (
        fighter_daily_history.groupby("FIGHTER_KEY")["WINS_TODAY"].cumsum() - fighter_daily_history["WINS_TODAY"]
    )

    fighter_daily_history["PRIOR_UFC_LOSSES"] = (
        fighter_daily_history["PRIOR_UFC_FIGHTS"] - fighter_daily_history["PRIOR_UFC_WINS"]
    )

    fighter_daily_history["PRIOR_UFC_WIN_RATE"] = (
        fighter_daily_history["PRIOR_UFC_WINS"] / fighter_daily_history["PRIOR_UFC_FIGHTS"]
    ).where(fighter_daily_history["PRIOR_UFC_FIGHTS"] > 0)


    ### Days since previous UFC appearance ###

    fighter_daily_history["PREVIOUS_UFC_FIGHT_DATE"] = (
        fighter_daily_history.groupby("FIGHTER_KEY")["DATE"].shift(1)
    )

    fighter_daily_history["DAYS_SINCE_LAST_FIGHT"] = (
        fighter_daily_history["DATE"] - fighter_daily_history["PREVIOUS_UFC_FIGHT_DATE"]
    ).dt.days

    return fighter_daily_history


def snapshot_stats(profile, history, as_of):
    """Use the same measurements and missing-data policy for JSON and SQL."""
    def number(value):
        return None if pd.isna(value) else float(value)

    dob = profile["DOB"]
    stats = {
        "age_years": (as_of - dob).days / 365.2425 if pd.notna(dob) else None,
        "height_inches": number(profile["HEIGHT_IN"]),
        "reach_inches": number(profile["REACH_IN"]),
        "prior_fights": int(history["PRIOR_UFC_FIGHTS"]),
        "prior_wins": int(history["PRIOR_UFC_WINS"]),
        "prior_losses": int(history["PRIOR_UFC_LOSSES"]),
        "prior_win_rate": number(history["PRIOR_UFC_WIN_RATE"]),
        "days_since_last_fight": number(history["DAYS_SINCE_LAST_FIGHT"]),
    }

    flags = [f"missing_{field}" for field, value in stats.items() if value is None]
    if stats["prior_fights"] == 0:
        flags.append("insufficient_history")

    return stats, flags
