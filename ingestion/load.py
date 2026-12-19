"""Map cleaned source records to PostgreSQL and write only new or changed rows."""
import csv
from collections import defaultdict
from operator import itemgetter

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from database.models import Bout, BoutFighter, Event, Fighter, RoundStats
from ingestion.cleaning import EVENT_NAMES, FIGHTER_NAMES, read_sources
from ingestion.round_stats import parse_round, seconds


OUTCOMES = {"W/L": "DECISIVE", "L/W": "DECISIVE", "D/D": "DRAW", "NC/NC": "NO_CONTEST"}
RESULTS = {"W": "WIN", "L": "LOSS", "D": "DRAW", "NC": "NO_CONTEST"}


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def fighter_rows(fighters):
    for row in records(fighters):
        yield {
            "ufcstats_id": row["URL"].split("/")[-1],
            "profile_url": row["URL"],
            "name": row["FIGHTER"],
            "date_of_birth": row["DOB"].date() if row["DOB"] else None,
            "height_inches": row["HEIGHT_IN"],
            "weight_lbs": row["WEIGHT_LBS"],
            "reach_inches": row["REACH_IN"],
            "stance": row["STANCE"],
        }


def event_rows(events):
    for row in records(events):
        yield {
            "ufcstats_id": row["URL"].split("/")[-1],
            "event_url": row["URL"],
            "name": row["EVENT"],
            "event_date": row["DATE"].date(),
            "location": row["LOCATION"],
        }


def bout_rows(fights, event_ids):
    for row in fights:
        yield {
            "ufcstats_id": row["URL"].split("/")[-1],
            "fight_url": row["URL"],
            "event_id": event_ids[row["EVENT"]],
            "weight_class": row["WEIGHTCLASS"].strip(),
            "outcome_type": OUTCOMES[row["OUTCOME"]],
            "method": row["METHOD"].strip() if row["METHOD"] else None,
            "ending_round": row["ROUND"],
            "ending_time_seconds": seconds(row["TIME"]),
            "time_format": row["TIME FORMAT"],
            "referee": row["REFEREE"],
            "details": row["DETAILS"],
        }


def participant_rows(appearances, bout_ids, fighter_ids):
    for row in appearances.itertuples(index=False):
        if row.FIGHT_URL not in bout_ids:
            continue

        result_a, result_b = row.OUTCOME.split("/")
        yield {
            "bout_id": bout_ids[row.FIGHT_URL],
            "fighter_id": fighter_ids[row.FIGHTER_KEY],
            "side": row.SIDE,
            "result": RESULTS[result_a if row.SIDE == "A" else result_b],
        }


def round_rows(path, fights, bout_ids, fighter_ids, errors):
    by_matchup = defaultdict(list)
    for fight in fights:
        by_matchup[fight["EVENT"], fight["BOUT"].strip()].append(fight)

    with path.open(encoding="utf-8-sig", newline="") as source:
        for number, row in enumerate(csv.DictReader(source), start=2):
            event = row["EVENT"].strip()
            event = EVENT_NAMES.get(event, event)
            matches = by_matchup[event, row["BOUT"].strip()]
            try:
                if len(matches) != 1:
                    raise ValueError("Ambiguous matchup" if matches else "No matching bout")

                fight = matches[0]
                if fight["URL"] not in bout_ids:
                    raise ValueError("Bout excluded for missing fighter profile")

                stats = parse_round(row)
                if stats["round_number"] > fight["ROUND"]:
                    raise ValueError("Round after bout ended")

                name = row["FIGHTER"].strip()
                name = FIGHTER_NAMES.get(name, name)
                if name == fight["FIGHTER_A"]:
                    key = fight["FIGHTER_A_KEY"]
                elif name == fight["FIGHTER_B"]:
                    key = fight["FIGHTER_B_KEY"]
                else:
                    raise ValueError("Fighter does not match either participant")

                stats["bout_id"] = bout_ids[fight["URL"]]
                stats["fighter_id"] = fighter_ids[key]
                yield stats
            except ValueError as error:
                errors.append({
                    "source_file": path.name, "source_row": number,
                    "error_message": str(error), "raw_data": row,
                })


def sync(connection, model, rows, counts):
    """Compare by source ID or composite key. Never delete absent records."""
    table = model.__table__
    keys = ["ufcstats_id"] if "ufcstats_id" in table.c else list(table.primary_key.columns.keys())
    identity = itemgetter(*keys)
    current = {}
    for stored in connection.execute(select(table)).mappings():
        current[identity(stored)] = stored

    seen = {}
    batch = []
    for row in rows:
        key = identity(row)
        if key in seen:
            # Two event aliases in the stats export describe identical rounds.
            if seen[key] != row:
                raise ValueError(f"Conflicting {table.name} key {key}")
            continue
        seen[key] = row

        previous = current.get(key)
        if previous is None:
            counts["rows_inserted"] += 1
        elif any(previous[field] != value for field, value in row.items()):
            counts["rows_updated"] += 1
        else:
            continue

        batch.append(row)
        if len(batch) == 500:
            upsert(connection, table, keys, batch)
            batch = []

    if batch:
        upsert(connection, table, keys, batch)


def upsert(connection, table, keys, batch):
    statement = insert(table)
    changes = {}
    for column in batch[0]:
        if column not in keys:
            changes[column] = statement.excluded[column]

    if "updated_at" in table.c:
        changes["updated_at"] = func.now()

    connection.execute(statement.on_conflict_do_update(index_elements=keys, set_=changes), batch)


def load_history(connection, directory, errors):
    sources = read_sources(directory)
    counts = {"rows_inserted": 0, "rows_updated": 0}
    sync(connection, Fighter, fighter_rows(sources["fighters"]), counts)
    sync(connection, Event, event_rows(sources["events"]), counts)

    profiles = dict(connection.execute(select(Fighter.profile_url, Fighter.id)).all())
    fighter_ids = {}
    for profile in sources["profiles"].itertuples():
        fighter_ids[profile.FIGHTER_KEY] = profiles[profile.URL]

    event_urls = dict(connection.execute(select(Event.event_url, Event.id)).all())
    event_ids = {}
    for event in sources["events"].itertuples():
        event_ids[event.EVENT] = event_urls[event.URL]

    fights = records(sources["fights"])
    valid = []
    for index, fight in zip(sources["fights"].index, fights):
        missing = []
        for side in ["A", "B"]:
            key = fight[f"FIGHTER_{side}_KEY"]
            if key not in fighter_ids:
                missing.append(key)

        if missing:
            errors.append({
                "source_file": "ufc_fight_results.csv",
                "source_row": int(index) + 2,
                "error_message": "Missing profile for " + ", ".join(missing),
                "raw_data": {"URL": fight["URL"], "BOUT": fight["BOUT"]},
            })
        else:
            valid.append(fight)

    sync(connection, Bout, bout_rows(valid, event_ids), counts)
    stored = dict(connection.execute(select(Bout.fight_url, Bout.id)).all())
    bout_ids = {fight["URL"]: stored[fight["URL"]] for fight in valid}
    participants = participant_rows(sources["appearances"], bout_ids, fighter_ids)
    sync(connection, BoutFighter, participants, counts)

    stats = round_rows(directory / "ufc_fight_stats.csv", fights, bout_ids, fighter_ids, errors)
    sync(connection, RoundStats, stats, counts)
    return counts
