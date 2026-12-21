"""Chronological UFC Elo ratings and pre-bout opponent strength."""
from dataclasses import dataclass

import pandas as pd

from training.performance import KEYS


START_RATING = 1500.0
K_FACTOR = 32
RATING_SCALE = 400
SCORES = {"WIN": 1.0, "LOSS": 0.0, "DRAW": 0.5}
OPPOSITE = {"WIN": "LOSS", "LOSS": "WIN", "DRAW": "DRAW", "NO_CONTEST": "NO_CONTEST"}
ELO_FIELDS = ["elo_rating", "opponent_elo_sum", "rated_opponents"]


@dataclass
class Rating:
    elo: float = START_RATING
    opponent_sum: float = 0.0
    meetings: int = 0

    def snapshot(self, fighter_id, day):
        return fighter_id, day, self.elo, self.opponent_sum, self.meetings


def rating_change(rating, opponent_rating, result):
    if result == "NO_CONTEST":
        return 0.0

    expected = 1 / (1 + 10 ** ((opponent_rating - rating) / RATING_SCALE))
    return K_FACTOR * (SCORES[result] - expected)


def paired_bouts(bouts):
    """Validate reciprocal appearances before processing a bout exactly once."""
    rows = bouts.itertuples(index=False)
    for first in rows:
        second = next(rows, None)
        if (
            second is None
            or first.bout_id != second.bout_id
            or first.fighter_id == second.fighter_id
            or first.opponent_id != second.fighter_id
            or second.opponent_id != first.fighter_id
            or OPPOSITE.get(first.result) != second.result
        ):
            raise ValueError(f"Invalid Elo pairing for bout {first.bout_id}.")

        yield first, second


def build_elo_history(fighter_bout_stats, *, as_of=None):
    """Return one pre-day snapshot per fighter and an optional exclusive cutoff.

    Repeat encounters, draws and no contests count toward opponent strength.
    No contests leave ratings unchanged. All bouts on one date use the same
    starting ratings, even when a fighter competes several times.
    """
    fields = ["fighter_id", "opponent_id", "event_date", "bout_id", "result"]
    bouts = fighter_bout_stats[fields].copy()
    bouts["event_date"] = pd.to_datetime(bouts["event_date"]).dt.normalize()
    if bouts.isna().any().any():
        raise ValueError("Elo requires complete fighter, opponent, date, bout and result fields.")

    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Invalid cutoff date.")
        cutoff = cutoff.normalize()
        bouts = bouts.loc[bouts["event_date"] < cutoff]

    if not bouts.groupby("bout_id").size().eq(2).all():
        raise ValueError("Each Elo bout requires exactly two appearances.")

    ratings = {}
    records = []
    bouts = bouts.sort_values(["event_date", "bout_id", "fighter_id"])
    for day, daily in bouts.groupby("event_date", sort=True):
        changes = {}
        for fighter_id in daily["fighter_id"].unique():
            if fighter_id not in ratings:
                ratings[fighter_id] = Rating()
            records.append(ratings[fighter_id].snapshot(fighter_id, day))
            changes[fighter_id] = 0.0

        for first, second in paired_bouts(daily):
            a = ratings[first.fighter_id]
            b = ratings[second.fighter_id]
            delta = rating_change(a.elo, b.elo, first.result)
            changes[first.fighter_id] += delta
            changes[second.fighter_id] -= delta

            a.opponent_sum += b.elo
            b.opponent_sum += a.elo
            a.meetings += 1
            b.meetings += 1

        for fighter_id, change in changes.items():
            ratings[fighter_id].elo += change

    if as_of is not None:
        for fighter_id, rating in ratings.items():
            records.append(rating.snapshot(fighter_id, cutoff))

    history = pd.DataFrame.from_records(records, columns=[*KEYS, *ELO_FIELDS])
    if history.empty:
        history = history.astype({
            "fighter_id": bouts["fighter_id"].dtype,
            "as_of_date": bouts["event_date"].dtype,
            "elo_rating": "float64",
            "opponent_elo_sum": "float64",
            "rated_opponents": "int64",
        })
    return history.sort_values(KEYS, ignore_index=True)
