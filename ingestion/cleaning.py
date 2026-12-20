"""Shared CSV cleaning for model preparation and PostgreSQL ingestion."""
import json
from pathlib import Path

import pandas as pd


def load_corrections(path):
    corrections = json.loads(path.read_text(encoding="utf-8"))

    # Two profiles must never claim the same fighter in the same division.
    claimed = set()
    for rule in corrections["weight_class_identities"]:
        for division in rule["weight_classes"]:
            identity = (rule["name"], division)
            if identity in claimed:
                raise ValueError(f"Overlapping identity rules for {identity}")
            claimed.add(identity)

    return corrections


CORRECTIONS = load_corrections(Path(__file__).with_name("corrections.json"))
EVENT_NAMES = CORRECTIONS["event_names"]
FIGHTER_NAMES = CORRECTIONS["fighter_names"]
PROFILE_URLS = CORRECTIONS["profile_urls"]


def height_to_inches(height):
    if pd.isna(height):
        return None

    feet, inches = height.replace('"', "").split("'")
    return int(feet) * 12 + int(inches)


def clean_fighters(raw):
    fighters = raw.replace("--", pd.NA).copy()
    fighters["FIGHTER"] = fighters["FIGHTER"].str.strip()
    fighters["DOB"] = pd.to_datetime(fighters["DOB"], errors="coerce")
    fighters["REACH_IN"] = pd.to_numeric(
        fighters["REACH"].str.replace('"', "", regex=False), errors="coerce"
    )
    fighters["HEIGHT_IN"] = fighters["HEIGHT"].apply(height_to_inches)
    fighters["WEIGHT_LBS"] = pd.to_numeric(
        fighters["WEIGHT"].str.replace(" lbs.", "", regex=False), errors="coerce"
    )
    return fighters


def clean_events(raw):
    events = raw.copy()
    events["EVENT"] = events["EVENT"].str.strip()
    events["DATE"] = pd.to_datetime(events["DATE"])

    known_urls = set(events["URL"])
    for missing in CORRECTIONS["missing_events"]:
        if missing["URL"] in known_urls:
            continue

        event = missing.copy()
        event["DATE"] = pd.Timestamp(event["DATE"])
        events = pd.concat([events, pd.DataFrame([event])], ignore_index=True)
        known_urls.add(event["URL"])

    return events


def clean_fights(raw, events):
    fights = raw.copy()
    fights["EVENT"] = fights["EVENT"].str.strip().replace(EVENT_NAMES)
    fights = fights.merge(
        events[["EVENT", "DATE", "LOCATION"]], on="EVENT", how="left", validate="many_to_one"
    )
    if fights["DATE"].isna().any():
        raise ValueError("Unmatched or undated event in fight results")

    fights = fights.drop_duplicates().copy()
    if fights["URL"].duplicated().any():
        raise ValueError("Conflicting results for the same fight URL")

    names = fights["BOUT"].str.split(" vs. ", n=1, expand=True, regex=False)
    if names.shape[1] != 2 or names.isna().any().any():
        raise ValueError("Expected two fighters per bout")

    for index, side in enumerate(["A", "B"]):
        column = f"FIGHTER_{side}"
        fights[column] = names[index].str.strip().replace(FIGHTER_NAMES)

    fights["FIGHTER_A_KEY"] = fights["FIGHTER_A"]
    fights["FIGHTER_B_KEY"] = fights["FIGHTER_B"]
    return fights


def resolve_fighter_identities(fighters, fights):
    """Keep the full roster separate from the profiles used for matchup joins."""
    fights = fights.copy()
    names = set(fights["FIGHTER_A"]) | set(fights["FIGHTER_B"])
    # Preserve the full roster, but don't guess between unresolved namesakes.
    names.difference_update(CORRECTIONS["unresolved_names"])
    profiles = fighters.loc[fighters["FIGHTER"].isin(names)].copy()

    for name, url in PROFILE_URLS.items():
        wrong_profile = profiles["FIGHTER"].eq(name) & profiles["URL"].ne(url)
        profiles = profiles.loc[~wrong_profile].copy()

    profiles["FIGHTER_KEY"] = profiles["FIGHTER"]
    for rule in CORRECTIONS["weight_class_identities"]:
        profile = profiles["URL"].str.endswith("/" + rule["profile_id"])
        profiles.loc[profile, "FIGHTER_KEY"] = rule["fighter_key"]

        division = fights["WEIGHTCLASS"].isin(rule["weight_classes"])
        for side in ["A", "B"]:
            fighter = fights[f"FIGHTER_{side}"].eq(rule["name"])
            fights.loc[fighter & division, f"FIGHTER_{side}_KEY"] = rule["fighter_key"]

    if profiles["FIGHTER_KEY"].duplicated().any():
        raise ValueError("Ambiguous fighter identity")

    return profiles, fights


def build_fighter_appearances(fights):
    sides = []
    for side, winning_outcome in [("A", "W/L"), ("B", "L/W")]:
        columns = ["URL", "DATE", "BOUT", "OUTCOME", f"FIGHTER_{side}", f"FIGHTER_{side}_KEY"]
        appearances = fights[columns].rename(columns={
            "URL": "FIGHT_URL",
            f"FIGHTER_{side}": "FIGHTER",
            f"FIGHTER_{side}_KEY": "FIGHTER_KEY",
        })
        appearances["SIDE"] = side
        appearances["WIN"] = appearances["OUTCOME"].eq(winning_outcome).astype(int)
        appearances["DECISIVE"] = appearances["OUTCOME"].isin(["W/L", "L/W"]).astype(int)
        sides.append(appearances)

    return pd.concat(sides, ignore_index=True)


def read_sources(data_dir):
    events = clean_events(pd.read_csv(data_dir / "ufc_event_details.csv"))
    fighters = clean_fighters(pd.read_csv(data_dir / "ufc_fighter_tott.csv"))
    fights = clean_fights(pd.read_csv(data_dir / "ufc_fight_results.csv"), events)
    profiles, fights = resolve_fighter_identities(fighters, fights)

    return {
        "events": events,
        "fighters": fighters,
        "profiles": profiles,
        "fights": fights,
        "appearances": build_fighter_appearances(fights),
    }
