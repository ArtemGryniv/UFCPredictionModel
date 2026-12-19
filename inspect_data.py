"""Build and inspect training data without writing files on import."""
from pathlib import Path

import pandas as pd

from features import build_daily_history
from ingestion.cleaning import read_sources
from model_config import FEATURE_COLUMNS, PROJECT_ROOT


def add_profile_features(fights, profiles):
    fights_with_profiles = fights.copy()
    for side in ["A", "B"]:
        key = f"FIGHTER_{side}_KEY"
        columns = ["FIGHTER_KEY", "HEIGHT_IN", "REACH_IN", "STANCE", "DOB", "URL"]
        profile = profiles[columns].rename(columns={
            "FIGHTER_KEY": key,
            "HEIGHT_IN": f"{side}_HEIGHT_IN",
            "REACH_IN": f"{side}_REACH_IN",
            "STANCE": f"{side}_STANCE",
            "DOB": f"{side}_DOB",
            "URL": f"{side}_PROFILE_URL",
        })
        fights_with_profiles = fights_with_profiles.merge(
            profile, on=key, how="left", validate="many_to_one"
        )

    days_per_year = 365.2425

    fights_with_profiles["A_AGE"] = (
        fights_with_profiles["DATE"]
        - fights_with_profiles["A_DOB"]
    ).dt.days / days_per_year

    fights_with_profiles["B_AGE"] = (
        fights_with_profiles["DATE"]
        - fights_with_profiles["B_DOB"]
    ).dt.days / days_per_year

    fights_with_profiles["AGE_DIFF"] = (
        fights_with_profiles["A_AGE"]
        - fights_with_profiles["B_AGE"]
    )

    fights_with_profiles["HEIGHT_DIFF"] = (
        fights_with_profiles["A_HEIGHT_IN"]
        - fights_with_profiles["B_HEIGHT_IN"]
    )

    fights_with_profiles["REACH_DIFF"] = (
        fights_with_profiles["A_REACH_IN"] - fights_with_profiles["B_REACH_IN"]
    )

    for side in ["A", "B"]:
        ages = fights_with_profiles[f"{side}_AGE"].dropna()
        if not ages.between(15, 70).all():
            raise ValueError("Unexpected age at fight date")

    return fights_with_profiles


def add_history(fights, appearances):
    history = build_daily_history(appearances)
    first = history.groupby("FIGHTER_KEY").head(1)
    if not first["PRIOR_UFC_FIGHTS"].eq(0).all() or first["PREVIOUS_UFC_FIGHT_DATE"].notna().any():
        raise ValueError("First appearance has prior history")
    if not history["PRIOR_UFC_WIN_RATE"].dropna().between(0, 1).all():
        raise ValueError("Invalid historical win rate")
    if not history["DAYS_SINCE_LAST_FIGHT"].dropna().gt(0).all():
        raise ValueError("History must precede the bout")

    columns = [
        "PRIOR_UFC_FIGHTS", "PRIOR_UFC_WINS", "PRIOR_UFC_LOSSES",
        "PRIOR_UFC_WIN_RATE", "PREVIOUS_UFC_FIGHT_DATE", "DAYS_SINCE_LAST_FIGHT",
    ]
    fights_with_history = fights.copy()
    for side in ["A", "B"]:
        key = f"FIGHTER_{side}_KEY"
        names = {"FIGHTER_KEY": key}
        for column in columns:
            names[column] = f"{side}_{column}"

        previous = history[["FIGHTER_KEY", "DATE", *columns]].rename(columns=names)
        fights_with_history = fights_with_history.merge(
            previous, on=[key, "DATE"], how="left", validate="many_to_one"
        )

    fights_with_history["PRIOR_FIGHTS_DIFF"] = (
        fights_with_history["A_PRIOR_UFC_FIGHTS"]
        - fights_with_history["B_PRIOR_UFC_FIGHTS"]
    )

    fights_with_history["PRIOR_WIN_RATE_DIFF"] = (
        fights_with_history["A_PRIOR_UFC_WIN_RATE"]
        - fights_with_history["B_PRIOR_UFC_WIN_RATE"]
    )

    fights_with_history["DAYS_SINCE_LAST_FIGHT_DIFF"] = (
        fights_with_history["A_DAYS_SINCE_LAST_FIGHT"]
        - fights_with_history["B_DAYS_SINCE_LAST_FIGHT"]
    )

    return fights_with_history


def training_rows(fights_with_history):
    phase1_rows = fights_with_history.loc[
        fights_with_history["OUTCOME"].isin(["W/L", "L/W"])
    ].copy()

    phase1_rows["TARGET"] = phase1_rows["OUTCOME"].map(
        {
            "W/L": 1,
            "L/W": 0
        }
    ).astype(int)

    phase1_rows = phase1_rows.sort_values(
        ["DATE", "URL"]
    ).reset_index(drop=True)
    phase1_output_columns = [
        "URL",
        "DATE",
        "EVENT",
        "BOUT",
        "WEIGHTCLASS",
        "FIGHTER_A",
        "FIGHTER_B",
        "FIGHTER_A_KEY",
        "FIGHTER_B_KEY",

        "TARGET",

        "A_AGE",
        "B_AGE",
        "A_HEIGHT_IN",
        "B_HEIGHT_IN",
        "A_REACH_IN",
        "B_REACH_IN",

        "A_PRIOR_UFC_FIGHTS",
        "B_PRIOR_UFC_FIGHTS",
        "A_PRIOR_UFC_WINS",
        "B_PRIOR_UFC_WINS",
        "A_PRIOR_UFC_LOSSES",
        "B_PRIOR_UFC_LOSSES",
        "A_PRIOR_UFC_WIN_RATE",
        "B_PRIOR_UFC_WIN_RATE",
        "A_PREVIOUS_UFC_FIGHT_DATE",
        "B_PREVIOUS_UFC_FIGHT_DATE",
        "A_DAYS_SINCE_LAST_FIGHT",
        "B_DAYS_SINCE_LAST_FIGHT",

        *FEATURE_COLUMNS
    ]

    phase1_model_data = phase1_rows[
        phase1_output_columns
    ].copy()

    assert phase1_model_data["URL"].is_unique
    assert phase1_model_data["TARGET"].isin([0, 1]).all()
    assert phase1_model_data["DATE"].is_monotonic_increasing

    assert (
        phase1_model_data["A_PRIOR_UFC_WINS"]
        + phase1_model_data["A_PRIOR_UFC_LOSSES"]
        == phase1_model_data["A_PRIOR_UFC_FIGHTS"]
    ).all()

    assert (
        phase1_model_data["B_PRIOR_UFC_WINS"]
        + phase1_model_data["B_PRIOR_UFC_LOSSES"]
        == phase1_model_data["B_PRIOR_UFC_FIGHTS"]
    ).all()

    for feature in FEATURE_COLUMNS:
        assert pd.api.types.is_numeric_dtype(
            phase1_model_data[feature]
        )

    forbidden_columns = {
        "OUTCOME",
        "METHOD",
        "ROUND",
        "TIME",
        "DETAILS"
    }

    assert forbidden_columns.isdisjoint(phase1_model_data.columns)
    return phase1_model_data


def prepare_data(data_dir=None, *, verbose=False):
    sources = read_sources(Path(data_dir) if data_dir else PROJECT_ROOT / "data")
    fights = add_profile_features(sources["fights"], sources["profiles"])
    history = add_history(fights, sources["appearances"])
    model_data = training_rows(history)

    if verbose:
        print("Fighter profiles:", len(sources["profiles"]))
        print("Unique fights:", len(fights))
        print("Training rows:", len(model_data))
        print(model_data[list(FEATURE_COLUMNS)].describe())

    return {
        "model_data": model_data,
        "profiles": sources["profiles"],
        "appearances": sources["appearances"],
        "fights": fights,
    }


def main():
    result = prepare_data(verbose=True)
    output_path = PROJECT_ROOT / "data/processed/phase1_model_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result["model_data"].to_csv(output_path, index=False)
    print("Saved modeling data to:", output_path)


if __name__ == "__main__":
    main()
