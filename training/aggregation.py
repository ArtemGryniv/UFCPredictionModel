"""Build one in-memory row per fighter per bout. These are post-fight observations."""
from itertools import groupby
from operator import itemgetter

import pandas as pd

from database.queries import get_bout_rounds
from training.audit import MEASURES, elapsed_rounds


DETAILS = (
    "bout_id", "fight_id", "event_id", "event_date", "weight_class",
    "outcome_type", "method", "time_format", "ending_round", "ending_time_seconds",
    "fighter_id", "side", "result",
)
COUNTS = [field for field in MEASURES if field != "control_seconds"]
OPPONENT_FIELDS = {
    "sig_strikes_absorbed": "sig_strikes_landed",
    "sig_strikes_faced": "sig_strikes_attempted",
    "knockdowns_suffered": "knockdowns",
    "takedowns_conceded": "takedowns_landed",
    "takedowns_faced": "takedowns_attempted",
    "opponent_control_seconds": "control_seconds",
}
EXPOSURE = (
    "fight_seconds", "stats_seconds", "control_measured_seconds",
    "measured_rounds", "control_measured_rounds",
)


def aggregate_bout(rows):
    """Pair rounds before summing so both sides use the same measured time."""
    first = rows[0]
    bout_id = first["bout_id"]
    durations = elapsed_rounds(first["time_format"], first["ending_round"], first["ending_time_seconds"])
    if not durations or sum(durations) <= 0:
        raise ValueError(f"Cannot calculate duration for bout {bout_id}")

    participants = {}
    rounds = {}
    for row in rows:
        side = row["side"]
        participant = participants.setdefault(side, row)
        if row["bout_id"] != bout_id or participant["fighter_id"] != row["fighter_id"]:
            raise ValueError(f"Inconsistent participants in bout {bout_id}")

        number = row["round_number"]
        if number is None:
            continue
        if not 1 <= number <= len(durations) or (side, number) in rounds:
            raise ValueError(f"Invalid or duplicate round {number} in bout {bout_id}")
        rounds[side, number] = row

    if set(participants) != {"A", "B"} or participants["A"]["fighter_id"] == participants["B"]["fighter_id"]:
        raise ValueError(f"Expected two distinct fighters in bout {bout_id}")

    measured = []
    control = []
    for number, seconds in enumerate(durations, start=1):
        a = rounds.get(("A", number))
        b = rounds.get(("B", number))
        if a is None or b is None:
            continue
        if any(a[field] is None or b[field] is None for field in COUNTS):
            continue

        measured.append(number)
        if a["control_seconds"] is None or b["control_seconds"] is None:
            continue
        if a["control_seconds"] + b["control_seconds"] > seconds:
            raise ValueError(f"Control exceeds elapsed time in bout {bout_id}, round {number}")
        control.append(number)

    exposure = {
        "fight_seconds": sum(durations),
        "stats_seconds": sum(durations[n - 1] for n in measured),
        "control_measured_seconds": sum(durations[n - 1] for n in control),
        "measured_rounds": len(measured),
        "control_measured_rounds": len(control),
    }
    totals = {}
    for side, participant in participants.items():
        record = {key: participant[key] for key in DETAILS}
        record.update(exposure)
        for field in MEASURES:
            included = control if field == "control_seconds" else measured
            record[field] = sum(rounds[side, n][field] for n in included) if included else None
        totals[side] = record

    for side, other in [("A", "B"), ("B", "A")]:
        totals[side]["opponent_id"] = totals[other]["fighter_id"]
        for field, source in OPPONENT_FIELDS.items():
            totals[side][field] = totals[other][source]

    return totals["A"], totals["B"]


def build_fighter_bout_stats(connection, *, before=None):
    """Read PostgreSQL once. Never use a bout's own totals to predict its outcome."""
    records = []
    for _, rows in groupby(get_bout_rounds(connection, before=before), key=itemgetter("bout_id")):
        records.extend(aggregate_bout(list(rows)))

    columns = [*DETAILS, "opponent_id", *EXPOSURE, *MEASURES, *OPPONENT_FIELDS]
    frame = pd.DataFrame.from_records(records, columns=columns)
    frame["event_date"] = pd.to_datetime(frame["event_date"])
    for field in [*MEASURES, *OPPONENT_FIELDS]:
        frame[field] = frame[field].astype("Int64")
    return frame
