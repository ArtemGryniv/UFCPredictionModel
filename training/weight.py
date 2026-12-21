"""Read-only development-set division analysis. Run python -m training.weight."""
import pandas as pd
from sqlalchemy import text

from database.connection import get_engine
from training.data import HOLDOUT_START
from weight_adjustment import division, division_gap


def transitions(appearances):
    """Keep only immediately consecutive appearances with unambiguous dates and divisions."""
    rows = appearances.sort_values(["fighter_id", "event_date"]).copy()
    ambiguous = rows.duplicated(["fighter_id", "event_date"], keep=False)
    rows.loc[ambiguous, "weight_class"] = None
    rows["previous"] = rows.groupby("fighter_id")["weight_class"].shift()
    rows["change"] = pd.array([
        division_gap(current, previous)
        for current, previous in zip(rows["weight_class"], rows["previous"])
    ], dtype="Int64")
    return rows.dropna(subset=["change"]).copy()


def prior_gaps(moves):
    """One decisive bout per row. Compare the opponents' previous divisions."""
    winners = moves.loc[moves["result"] == "WIN", ["bout_id", "previous"]]
    losers = moves.loc[moves["result"] == "LOSS", ["bout_id", "previous"]]
    pairs = winners.merge(losers, on="bout_id", suffixes=("_winner", "_loser"), validate="1:1")
    pairs["gap"] = [
        division_gap(winner, loser)
        for winner, loser in zip(pairs["previous_winner"], pairs["previous_loser"])
    ]
    return pairs


def main():
    query = text("""
        SELECT bf.fighter_id, b.id AS bout_id, e.event_date, b.weight_class, bf.result
        FROM bout_fighters bf
        JOIN bouts b ON b.id = bf.bout_id
        JOIN events e ON e.id = b.event_id
        WHERE e.event_date < :before
    """)
    with get_engine().connect() as connection:
        rows = pd.read_sql(query, connection, params={"before": HOLDOUT_START})

    labels = rows.drop_duplicates("bout_id")["weight_class"]
    print("Unclassified bouts", labels[labels.map(division).isna()].value_counts())
    moves = transitions(rows)
    print("Appearances", len(rows), "fighters", rows["fighter_id"].nunique())
    print("Comparable transitions", len(moves))
    print(pd.crosstab(moves["change"], moves["result"]))
    print("Prior division gap (winner minus loser)")
    print(prior_gaps(moves)["gap"].value_counts().sort_index())


if __name__ == "__main__":
    main()
