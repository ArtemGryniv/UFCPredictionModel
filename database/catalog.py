"""Build the in-memory serving catalog from one PostgreSQL snapshot batch."""
from datetime import timedelta

from database.queries import get_latest_snapshots
from features import FEATURE_VERSION
from ingestion.cleaning import CORRECTIONS


STAT_FIELDS = (
    "age_years", "height_inches", "reach_inches", "prior_fights",
    "prior_wins", "prior_losses", "prior_win_rate", "days_since_last_fight",
)


def build_catalog_from_db(connection):
    rows = get_latest_snapshots(connection, FEATURE_VERSION)
    if not rows or any(row["as_of_date"] is None for row in rows):
        raise ValueError(
            "Missing or incomplete PostgreSQL snapshots. Run python -m ingestion.run "
            "and python -m snapshots.run before starting the API."
        )

    as_of = rows[0]["as_of_date"]
    data_through = as_of - timedelta(days=1)
    labels = {}
    for rule in CORRECTIONS["weight_class_identities"]:
        labels[rule["profile_id"]] = rule["fighter_key"]

    fighters = []
    for row in rows:
        if row["data_through"] != data_through:
            raise ValueError("Inconsistent snapshot coverage. Run python -m snapshots.run.")

        fighter_id = row["ufcstats_id"]
        previous = row["last_fight_date"]
        fighters.append({
            "id": fighter_id,
            "name": row["name"],
            "label": labels.get(fighter_id, row["name"]),
            "aliases": [row["name"]],
            "profile_url": row["profile_url"],
            "last_fight_date": previous.isoformat() if previous else None,
            "stats": {field: row[field] for field in STAT_FIELDS},
            "prediction_eligible": row["prediction_eligible"],
            "data_quality_flags": row["data_quality_flags"],
        })

    return {
        "revision": rows[0]["revision"],
        "schema_version": 1,
        "feature_version": FEATURE_VERSION,
        "feature_as_of": as_of.isoformat(),
        "data_through": data_through.isoformat(),
        "fighters": fighters,
    }
