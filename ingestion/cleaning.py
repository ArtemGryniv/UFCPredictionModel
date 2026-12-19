"""Shared CSV cleaning for model preparation and PostgreSQL ingestion."""
import pandas as pd


EVENT_NAMES = {
    "UFC Fight Night: Lopes vs. Silva": "Noche UFC: Lopes vs. Silva",
    "UFC Fight Night: Grasso vs. Shevchenko 2": "Noche UFC: Grasso vs. Shevchenko 2",
}

FIGHTER_NAMES = {
    "Cam Nelson": "Cameron Nelson",
    "Hector Santiago": "Hector de Sousa Santiago",
    "Kai Kamaka III": "Kai Kamaka",
    "Levi Rodrigues Jr.": "Levi Rodrigues",
    "Michael Aswell Jr.": "Michael Aswell",
    "Patricio Pitbull": "Patricio Freire",
    "Rafael Cerquiera": "Rafael Cerqueira",
    "Shem Rock": "Shaqueme Rock",
    "Waldo Cortes Acosta": "Waldo Cortes-Acosta",
    "YiSak Lee": "Yi Sak Lee",
    "Zach Reese": "Zachary Reese"
}

PROFILE_URLS = {
    "Jean Silva":
        "http://ufcstats.com/fighter-details/52ef95b5860fb28c",

    "Joey Gomez":
        "http://ufcstats.com/fighter-details/0778f94eb5d588a5",

    "Michael McDonald":
        "http://ufcstats.com/fighter-details/d0314416a7f26527",

    "Mike Davis":
        "http://ufcstats.com/fighter-details/fb3e61720be4690c",

    "Victor Valenzuela":
        "http://ufcstats.com/fighter-details/078695e385ec2f57"
}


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

    # The original event export omitted this card.
    missing = {
        "EVENT": "UFC - Road to UFC 4.6",
        "URL": "http://ufcstats.com/event-details/8fbcd82bf7f352bf",
        "DATE": pd.Timestamp("2025-08-22"),
        "LOCATION": "Shanghai, Hebei, China",
    }
    if missing["URL"] not in set(events["URL"]):
        events = pd.concat([events, pd.DataFrame([missing])], ignore_index=True)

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
    profiles = fighters.loc[fighters["FIGHTER"].isin(names)].copy()

    for name, url in PROFILE_URLS.items():
        wrong_profile = profiles["FIGHTER"].eq(name) & profiles["URL"].ne(url)
        profiles = profiles.loc[~wrong_profile].copy()

    profiles["FIGHTER_KEY"] = profiles["FIGHTER"]
    profiles.loc[profiles["URL"].str.endswith("/294aa73dbf37d281"), "FIGHTER_KEY"] = "Bruno Silva [FLW]"
    profiles.loc[profiles["URL"].str.endswith("/12ebd7d157e91701"), "FIGHTER_KEY"] = "Bruno Silva [MW]"

    for side in ["A", "B"]:
        key = f"FIGHTER_{side}_KEY"
        bruno = fights[f"FIGHTER_{side}"].eq("Bruno Silva")
        lower_weight = fights["WEIGHTCLASS"].isin(["Flyweight Bout", "Bantamweight Bout"])
        middleweight = fights["WEIGHTCLASS"].eq("Middleweight Bout")
        fights.loc[bruno & lower_weight, key] = "Bruno Silva [FLW]"
        fights.loc[bruno & middleweight, key] = "Bruno Silva [MW]"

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
