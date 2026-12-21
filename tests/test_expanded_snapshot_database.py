"""Write v2 against disposable PostgreSQL history and verify transaction boundaries."""
from datetime import date
from unittest.mock import patch

import pandas as pd
from sqlalchemy import insert, select, text, update

from database.expanded_snapshots import refresh_expanded_snapshots, run_expanded_snapshots
from database.models import Bout, BoutFighter, Event, EXPANDED_VERSION, FeatureSnapshot, Fighter
from features import FEATURE_VERSION
from snapshots.run import refresh_snapshots
from training.expanded_snapshots import build_expanded_snapshots

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


TABLE = FeatureSnapshot.__table__


class ExpandedSnapshotDatabaseTests(TemporaryDatabase):
    def setUp(self):
        self.conn = self.engine.connect()
        self.addCleanup(self.conn.close)
        self.conn.begin()
        event_id = self.conn.scalar(insert(Event).values(
            ufcstats_id="e" * 16, name="Test", event_url="event", event_date=date(2024, 1, 1)
        ).returning(Event.id))
        self.bout = self.conn.scalar(insert(Bout).values(
            event_id=event_id, ufcstats_id="b" * 16, fight_url="fight",
            outcome_type="DECISIVE", method="KO/TKO", weight_class="Lightweight",
            ending_round=1, ending_time_seconds=120, time_format="3 Rnd (5-5-5)",
        ).returning(Bout.id))

        for side, result in [("A", "WIN"), ("B", "LOSS")]:
            fighter = self.conn.scalar(insert(Fighter).values(
                name=side, provisional_key=side
            ).returning(Fighter.id))
            self.conn.execute(insert(BoutFighter).values(
                bout_id=self.bout, fighter_id=fighter, side=side, result=result
            ))

    def rows(self, version):
        query = select(TABLE).where(TABLE.c.feature_version == version).order_by(
            TABLE.c.fighter_id, TABLE.c.as_of_date
        )
        return self.conn.execute(query).mappings().all()

    def test_repeat_and_correct_history_without_touching_v1(self):
        refresh_snapshots(self.conn)
        original = self.rows(FEATURE_VERSION)
        report = refresh_expanded_snapshots(self.conn)
        self.assertEqual(report, {
            "historical": 2, "latest": 2, "as_of": "2024-01-02",
            "rows_inserted": 4, "rows_updated": 0,
        })
        debut, winner, _, loser = self.rows(EXPANDED_VERSION)
        self.assertIsNone(debut["last_fight_date"])
        self.assertIsNone(winner["age_years"])
        self.assertIsNone(winner["sig_strike_accuracy"])
        self.assertEqual(winner["octagon_minutes"], 2)
        self.assertEqual(winner["ko_win_rate"], 1)
        self.assertEqual(loser["ko_loss_rate"], 1)

        repeated = refresh_expanded_snapshots(self.conn)
        self.assertEqual((repeated["rows_inserted"], repeated["rows_updated"]), (0, 0))
        self.conn.execute(update(Bout).where(Bout.id == self.bout).values(method="Submission"))
        corrected = refresh_expanded_snapshots(self.conn)
        self.assertEqual((corrected["rows_inserted"], corrected["rows_updated"]), (0, 2))
        self.assertEqual(self.rows(EXPANDED_VERSION)[1]["submission_win_rate"], 1)
        self.assertEqual(self.rows(FEATURE_VERSION), original)

    def test_caller_can_rollback_and_incomplete_write_fails(self):
        point = self.conn.begin_nested()
        refresh_expanded_snapshots(self.conn)
        point.rollback()
        self.assertEqual(self.rows(EXPANDED_VERSION), [])
        with patch("database.expanded_snapshots.save_snapshots", return_value={}):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                refresh_expanded_snapshots(self.conn)

    def test_invalid_batches_fail_before_writing(self):
        valid = build_expanded_snapshots(self.conn)
        for invalid in [
            valid.iloc[:-1],
            pd.concat([valid, valid.iloc[:1]]),
            valid.assign(feature_version=FEATURE_VERSION),
            valid.assign(octagon_minutes=1),
            valid.drop(columns="elo_rating"),
        ]:
            with patch("database.expanded_snapshots.build_expanded_snapshots", return_value=invalid):
                with self.assertRaises(ValueError):
                    refresh_expanded_snapshots(self.conn)
        self.assertEqual(self.rows(EXPANDED_VERSION), [])
        self.assertEqual(self.rows(FEATURE_VERSION), [])

    def test_manual_backfill_obeys_weekly_lock(self):
        self.conn.execute(text("SELECT pg_advisory_xact_lock(67530809)"))
        with self.assertRaisesRegex(RuntimeError, "in progress"):
            run_expanded_snapshots(self.engine)
