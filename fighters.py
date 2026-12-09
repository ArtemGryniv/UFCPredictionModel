"""Precomputed fighter snapshots and real-fighter matchup predictions."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from features import build_daily_history
from model_config import FEATURE_COLUMNS, MODEL_PATH, MODEL_VERSION, PROJECT_ROOT
from predict import load_model, predict_matchup

SNAPSHOT_PATH = PROJECT_ROOT / "data/processed/fighter_snapshots.json"
FEATURE_VERSION = "phase1-six-differences-v1"


def build_snapshots(profiles, appearances, *, as_of):
    """Use only appearances strictly before as_of, matching training semantics."""
    as_of = pd.Timestamp(as_of).normalize()
    if pd.isna(as_of):
        raise ValueError("A valid snapshot date is required.")
    if profiles["FIGHTER_KEY"].duplicated().any() or profiles["URL"].duplicated().any():
        raise ValueError("Fighter identities must be unique before building snapshots.")
    if appearances["DATE"].isna().any():
        raise ValueError("History contains missing dates.")
    eligible = appearances.loc[appearances["DATE"] < as_of].copy()
    unknown = set(eligible["FIGHTER_KEY"]) - set(profiles["FIGHTER_KEY"])
    # Unmatched profiles cannot receive stable IDs. Keep opponent appearances
    # in their own histories and report every excluded identity explicitly.
    excluded = eligible.loc[eligible["FIGHTER_KEY"].isin(unknown)]
    data_through = eligible["DATE"].max()
    eligible = eligible.loc[~eligible["FIGHTER_KEY"].isin(unknown)]
    # A zero-result placeholder lets the shared historical calculation provide
    # features BEFORE as_of, including the fighter's last real recorded result.
    placeholders = pd.DataFrame({
        "FIGHTER_KEY": profiles["FIGHTER_KEY"], "DATE": as_of, "WIN": 0, "DECISIVE": 0,
    })
    history = build_daily_history(pd.concat([eligible, placeholders], ignore_index=True))
    current = history.loc[history["DATE"] == as_of].set_index("FIGHTER_KEY")
    aliases = eligible.groupby("FIGHTER_KEY")["FIGHTER"].agg(lambda names: sorted(set(names)))
    records = []
    for _, profile in profiles.sort_values("URL").iterrows():
        key = profile["FIGHTER_KEY"]
        row = current.loc[key]
        def number(value):
            return None if pd.isna(value) else float(value)
        previous = row["PREVIOUS_UFC_FIGHT_DATE"]
        dob = profile["DOB"]
        stats = {
            "age_years": number((as_of - dob).days / 365.2425) if pd.notna(dob) else None,
            "height_inches": number(profile["HEIGHT_IN"]),
            "reach_inches": number(profile["REACH_IN"]),
            "prior_fights": int(row["PRIOR_UFC_FIGHTS"]),
            "prior_wins": int(row["PRIOR_UFC_WINS"]),
            "prior_losses": int(row["PRIOR_UFC_LOSSES"]),
            "prior_win_rate": number(row["PRIOR_UFC_WIN_RATE"]),
            "days_since_last_fight": number(row["DAYS_SINCE_LAST_FIGHT"]),
        }
        flags = [f"missing_{field}" for field, value in stats.items() if value is None]
        if stats["prior_fights"] == 0:
            flags.append("insufficient_history")
        records.append({
            "id": profile["URL"].rstrip("/").rsplit("/", 1)[-1],
            "name": profile["FIGHTER"], "label": key,
            "profile_url": profile["URL"],
            "aliases": aliases.get(key, []),
            "last_fight_date": previous.date().isoformat() if pd.notna(previous) else None,
            "stats": stats, "prediction_eligible": stats["prior_fights"] > 0,
            "data_quality_flags": flags,
        })
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Duplicate stable fighter IDs.")
    return {
        "schema_version": 1, "feature_version": FEATURE_VERSION,
        "feature_as_of": as_of.date().isoformat(),
        "data_through": data_through.date().isoformat() if pd.notna(data_through) else None,
        "excluded_profiles": sorted(unknown),
        "excluded_appearance_count": len(excluded),
        "history_policy": "Strictly before feature_as_of; decisive outcomes count toward records; draws/NCs count for inactivity.",
        "fighters": records,
    }


def build_catalog(path=SNAPSHOT_PATH):
    from inspect_data import prepare_data
    prepared = prepare_data()
    appearances = prepared["appearances"]
    if appearances["DATE"].isna().any():
        raise ValueError("History contains missing dates.")
    cutoff = appearances["DATE"].max().normalize() + pd.Timedelta(days=1)
    catalog = build_snapshots(prepared["profiles"], appearances, as_of=cutoff)
    catalog["source_sha256"] = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in sorted((PROJECT_ROOT / "data").glob("*.csv"))
    }
    catalog["build_report"] = {
        "unique_bouts": int(prepared["fights"]["URL"].nunique()),
        "fighters": len(catalog["fighters"]),
        "eligible_fighters": sum(f["prediction_eligible"] for f in catalog["fighters"]),
        "excluded_profiles": catalog["excluded_profiles"],
        "excluded_appearance_count": catalog["excluded_appearance_count"],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n")
    return catalog


def matchup_features(fighter_a, fighter_b):
    fields = ("age_years", "height_inches", "reach_inches", "prior_fights",
              "prior_win_rate", "days_since_last_fight")
    return {
        feature: None if a is None or b is None else a - b
        for feature, field in zip(FEATURE_COLUMNS, fields)
        for a, b in [(fighter_a["stats"][field], fighter_b["stats"][field])]
    }


class FighterPredictor:
    """Load once, then search and predict without scanning raw history."""
    def __init__(self, snapshot_path=SNAPSHOT_PATH, *, model_path=MODEL_PATH):
        self.catalog = json.loads(Path(snapshot_path).read_text())
        if self.catalog["schema_version"] != 1 or self.catalog["feature_version"] != FEATURE_VERSION:
            raise ValueError("Unsupported fighter snapshot version.")
        self.fighters = {f["id"]: f for f in self.catalog["fighters"]}
        self.model = load_model(model_path)

    def search(self, query, limit=20):
        query = query.strip().casefold()
        if not 1 <= limit <= 100:
            raise ValueError("Search limit must be between 1 and 100.")
        matches = [f for f in self.fighters.values()
                   if any(query in name.casefold() for name in [f["name"], f["label"], *f["aliases"]])]
        return sorted(matches, key=lambda f: (f["label"].casefold(), f["id"]))[:limit]

    def resolve(self, name_or_id):
        value = name_or_id.strip()
        if value in self.fighters:
            return self.fighters[value]
        matches = [f for f in self.fighters.values()
                   if value.casefold() in {name.casefold() for name in [f["name"], f["label"], *f["aliases"]]}]
        if not matches:
            raise ValueError(f"Unknown fighter: {name_or_id}. Search for a name or use a fighter ID.")
        if len(matches) > 1:
            choices = ", ".join(f'{f["label"]} ({f["id"]})' for f in matches)
            raise ValueError(f"Ambiguous fighter name; select an ID: {choices}")
        return matches[0]

    def predict(self, fighter_a, fighter_b):
        a, b = self.resolve(fighter_a), self.resolve(fighter_b)
        if a["id"] == b["id"]:
            raise ValueError("Choose two different fighters.")
        for fighter in (a, b):
            if not fighter["prediction_eligible"]:
                raise ValueError(f'Insufficient history for {fighter["label"]}: at least one recorded decisive fight is required.')
        features = matchup_features(a, b)
        return {
            "fighter_a": a, "fighter_b": b,
            **predict_matchup(features, model=self.model),
            "features": features, "model_version": MODEL_VERSION,
            "feature_version": FEATURE_VERSION,
            "feature_as_of": self.catalog["feature_as_of"],
            "data_through": self.catalog["data_through"],
            "estimate_type": "historical snapshot; not a live or scheduled-fight forecast",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    search = sub.add_parser("search")
    search.add_argument("query")
    predict = sub.add_parser("predict")
    predict.add_argument("fighter_a")
    predict.add_argument("fighter_b")
    args = parser.parse_args()
    try:
        if args.command == "build":
            catalog = build_catalog()
            result = {"saved_to": str(SNAPSHOT_PATH), "data_through": catalog["data_through"], **catalog["build_report"]}
        else:
            service = FighterPredictor()
            result = service.search(args.query) if args.command == "search" else service.predict(args.fighter_a, args.fighter_b)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
