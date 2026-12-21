"""Pre-fight form, decisive records and finish counts for expanded snapshots."""
from collections import deque
from datetime import timedelta
from itertools import groupby
from operator import attrgetter
import warnings

import pandas as pd

from training.performance import KEYS


METHODS = {
    "KO/TKO": "ko",
    "Submission": "submission",
    "TKO - Doctor's Stoppage": "doctor_stoppage",
}
RECENT = {
    "last_3_stats_seconds": "stats_seconds",
    "last_3_sig_landed": "sig_strikes_landed",
    "last_3_sig_absorbed": "sig_strikes_absorbed",
    "last_3_takedowns_faced": "takedowns_faced",
    "last_3_takedowns_conceded": "takedowns_conceded",
}
RECORD = [
    "prior_fights", "prior_wins", "prior_losses", "win_streak", "loss_streak",
    "ko_wins", "ko_losses", "submission_wins", "submission_losses",
    "doctor_stoppage_wins", "doctor_stoppage_losses",
]
FORM_COUNTS = [*RECORD, "last_3_wins", "last_5_wins", "fights_last_365_days", *RECENT]


def update_record(record, results, bout):
    if bout.result in ("DRAW", "NO_CONTEST"):
        return

    results.append(bout.result)
    record["prior_fights"] += 1
    if bout.result == "WIN":
        suffix = "wins"
        record["win_streak"] += 1
        record["loss_streak"] = 0
    else:
        suffix = "losses"
        record["loss_streak"] += 1
        record["win_streak"] = 0

    record[f"prior_{suffix}"] += 1
    method = METHODS.get(bout.method)
    if method:
        record[f"{method}_{suffix}"] += 1


def fighter_history(fighter_id, appearances, cutoff):
    record = dict.fromkeys(RECORD, 0)
    results = deque(maxlen=5)
    performance = deque(maxlen=3)
    activity = deque()

    def snapshot(day):
        start = day - timedelta(days=365)
        while activity and activity[0] < start:
            activity.popleft()

        row = {"fighter_id": fighter_id, "as_of_date": day, **record}
        row["last_3_wins"] = list(results)[-3:].count("WIN")
        row["last_5_wins"] = results.count("WIN")
        row["fights_last_365_days"] = len(activity)
        for field, source in RECENT.items():
            row[field] = sum(getattr(bout, source) for bout in performance)
        return row

    for day, fights in groupby(appearances, key=attrgetter("event_date")):
        yield snapshot(day)
        for bout in fights:
            activity.append(day)
            performance.append(bout)
            update_record(record, results, bout)

    if cutoff is not None:
        yield snapshot(cutoff)


def build_form_history(fighter_bout_stats, *, as_of=None):
    """Match performance history dates. Only earlier days can affect each row.

    Without intra-day timestamps, break ties by stable source fight ID. This is
    an approximation for subsequent streaks and windows splitting a fight day.
    """
    fields = ["fighter_id", "bout_id", "event_date", "result", "method", *RECENT.values()]
    bouts = fighter_bout_stats[fields].copy()
    if bouts[["fighter_id", "bout_id", "event_date"]].isna().any().any():
        raise ValueError("Each appearance needs a fighter, bout and date.")
    if bouts.duplicated(["fighter_id", "bout_id"]).any():
        raise ValueError("Duplicate fighter-bout appearance.")

    bouts["event_date"] = pd.to_datetime(bouts["event_date"]).dt.normalize()
    cutoff = None
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if pd.isna(cutoff):
            raise ValueError("Invalid cutoff date.")
        cutoff = cutoff.normalize()
        bouts = bouts.loc[bouts["event_date"] < cutoff].copy()

    if not bouts["result"].isin(["WIN", "LOSS", "DRAW", "NO_CONTEST"]).all():
        raise ValueError("Unknown fight result.")
    seconds = bouts["stats_seconds"]
    if seconds.isna().any() or (seconds < 0).any():
        raise ValueError("Missing or negative measured time.")
    counts = list(RECENT.values())
    if bouts.loc[seconds > 0, counts].isna().any().any():
        raise ValueError("Missing recent counts for measured rounds.")
    if bouts.loc[seconds == 0, counts].fillna(0).ne(0).any().any():
        raise ValueError("Nonzero recent counts without measured rounds.")
    bouts[counts] = bouts[counts].fillna(0).astype("int64")

    order = ["fighter_id", "event_date"]
    tied = bouts.duplicated(order, keep=False)
    if tied.any():
        if "fight_id" not in fighter_bout_stats:
            raise ValueError("Same-day appearances need source fight_id values.")
        bouts["fight_id"] = fighter_bout_stats["fight_id"]
        if bouts.loc[tied, "fight_id"].isna().any() or bouts.duplicated(order + ["fight_id"]).any():
            raise ValueError("Same-day appearances need distinct source fight_id values.")
        days = len(bouts.loc[tied, order].drop_duplicates())
        warnings.warn(f"Using source fight_id order for {days} same-day fighter groups.", stacklevel=2)
        order.append("fight_id")

    appearances = bouts.sort_values(order).itertuples(index=False)
    rows = []
    for fighter_id, fights in groupby(appearances, key=attrgetter("fighter_id")):
        rows.extend(fighter_history(fighter_id, fights, cutoff))

    history = pd.DataFrame(rows, columns=KEYS + FORM_COUNTS)
    history["as_of_date"] = history["as_of_date"].astype(bouts["event_date"].dtype)
    history["fighter_id"] = history["fighter_id"].astype(bouts["fighter_id"].dtype)
    history[FORM_COUNTS] = history[FORM_COUNTS].astype("int64")
    return history


def form_rates(history):
    """Preview generated columns from merged form, performance and snapshot_stats values."""
    rates = history[KEYS].copy()
    decisive = history["prior_fights"].replace(0, float("nan"))
    appearances = history["prior_appearances"].replace(0, float("nan"))
    measured = history["last_3_stats_seconds"].replace(0, float("nan"))
    faced = history["last_3_takedowns_faced"].replace(0, float("nan"))

    rates["age_squared_centered"] = (history["age_years"].astype(float) - 30) ** 2
    rates["octagon_minutes"] = history["fight_seconds"] / 60
    rates["last_3_win_rate"] = history["last_3_wins"] / decisive.clip(upper=3)
    rates["last_5_win_rate"] = history["last_5_wins"] / decisive.clip(upper=5)
    differential = history["last_3_sig_landed"] - history["last_3_sig_absorbed"]
    rates["last_3_sig_differential"] = 60 * differential / measured
    rates["last_3_takedown_defense"] = 1 - history["last_3_takedowns_conceded"] / faced

    rates["ko_win_rate"] = history["ko_wins"] / decisive
    rates["submission_win_rate"] = history["submission_wins"] / decisive
    rates["finish_rate"] = (history["ko_wins"] + history["submission_wins"]) / decisive
    rates["ko_loss_rate"] = history["ko_losses"] / decisive
    rates["submission_loss_rate"] = history["submission_losses"] / decisive
    rates["avg_fight_seconds"] = history["fight_seconds"] / appearances
    return rates
