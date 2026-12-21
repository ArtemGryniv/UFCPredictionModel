"""Check historical snapshots after changing source results and statistics."""
from datetime import date

import pandas as pd
from sqlalchemy import case, update

from database.models import BoutFighter, RoundStats
from training.expanded_snapshots import build_expanded_snapshots

if __package__:
    from .test_database import TemporaryDatabase
    from .test_snapshot_validation import insert_history
else:
    from test_database import TemporaryDatabase
    from test_snapshot_validation import insert_history


def history(connection, cutoff=None):
    frame = build_expanded_snapshots(connection, as_of=cutoff)
    frame["as_of_date"] = pd.to_datetime(frame["as_of_date"])
    indexed = frame.set_index(["as_of_date", "fighter_id"])
    if not indexed.index.is_unique:
        raise AssertionError("Duplicate fighter-date snapshots.")
    return indexed.sort_index()


class SnapshotLeakageTests(TemporaryDatabase):
    def test_reversing_a_result_and_changing_stats_only_affects_later_dates(self):
        with self.engine.begin() as connection:
            first, _, bouts = insert_history(connection)
            original = history(connection)
            cutoff = date(2024, 1, 2)
            through_rematch = original.loc[:pd.Timestamp(cutoff)]
            self.assertEqual(len(through_rematch), 4)

            connection.execute(
                update(BoutFighter).where(BoutFighter.bout_id == bouts[1])
                .values(result=case((BoutFighter.result == "WIN", "LOSS"), else_="WIN"))
            )
            connection.execute(
                update(RoundStats).where(RoundStats.bout_id == bouts[1], RoundStats.fighter_id == first)
                .values(takedowns_landed=0)
            )
            modified = history(connection)
            truncated = history(connection, cutoff)

        pd.testing.assert_frame_equal(through_rematch, modified.loc[:pd.Timestamp(cutoff)])
        pd.testing.assert_frame_equal(through_rematch, truncated, check_dtype=False)
        latest = (pd.Timestamp("2024-01-03"), first)
        for field in ("elo_rating", "prior_wins", "win_streak", "submission_wins", "takedowns_landed"):
            self.assertNotEqual(original.at[latest, field], modified.at[latest, field], field)
