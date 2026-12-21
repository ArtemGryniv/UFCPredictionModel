"""Exercise the actual experiment queries against a small in-memory history."""
import unittest

import pandas as pd
from sqlalchemy import create_engine, text

from database.models import EXPANDED_VERSION
from training.experiment_data import differences, load_development


class ExperimentDataTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        self.connection = engine.connect()
        self.addCleanup(self.connection.close)
        statements = [
            "CREATE TABLE events (id INTEGER, event_date DATE)",
            "CREATE TABLE bouts (id INTEGER, event_id INTEGER, fight_url TEXT, outcome_type TEXT)",
            "CREATE TABLE bout_fighters (bout_id INTEGER, fighter_id INTEGER, side TEXT, result TEXT)",
            """CREATE TABLE feature_snapshots (
                fighter_id INTEGER, as_of_date DATE, feature_version TEXT,
                data_through DATE, last_fight_date DATE, prior_win_rate REAL, elo_rating REAL
            )""",
            "INSERT INTO events VALUES (1, '2025-01-01'), (2, '2025-02-01'), (3, '2026-01-01')",
            """INSERT INTO bouts VALUES
                (1,1,'z','DECISIVE'), (2,1,'a','DECISIVE'), (3,2,'draw','DRAW'), (4,3,'future','DECISIVE')""",
            """INSERT INTO bout_fighters VALUES
                (1,1,'A','WIN'), (1,2,'B','LOSS'), (2,3,'A','LOSS'), (2,1,'B','WIN'),
                (3,1,'A','DRAW'), (3,3,'B','DRAW'), (4,2,'A','WIN'), (4,3,'B','LOSS')""",
            """INSERT INTO feature_snapshots VALUES
                (1,'2025-01-01',:version,'2024-12-31',NULL,NULL,1500),
                (2,'2025-01-01',:version,'2024-12-31',NULL,0.3,1450),
                (3,'2025-01-01',:version,'2024-12-31',NULL,0.4,1550),
                (1,'2025-02-01',:version,'2025-01-31','2025-01-01',1,1540),
                (3,'2025-02-01',:version,'2025-01-31','2025-01-01',0.2,1530),
                (1,'2025-01-01','legacy','2024-12-31',NULL,NULL,NULL),
                (1,'2025-01-02',:version,'2025-01-01','2025-01-01',1,1540),
                (2,'2026-01-01',:version,'2025-12-31','2025-01-01',0.5,1530)""",
        ]
        for statement in statements:
            self.connection.execute(text(statement), {"version": EXPANDED_VERSION})

    def test_fight_days_exclude_holdout_and_old_publication_cutoffs(self):
        fights, history = load_development(self.connection)
        self.assertEqual(fights["URL"].tolist(), ["a", "z"])
        self.assertEqual(fights["TARGET"].tolist(), [0, 1])
        self.assertEqual(len(history), 5)
        self.assertEqual(history["as_of_date"].max(), pd.Timestamp("2025-02-01"))
        self.assertEqual(history["feature_version"].unique().tolist(), [EXPANDED_VERSION])

    def test_smoothed_rates_swaps_and_input_order(self):
        fights, history = load_development(self.connection)
        subset = fights.iloc[::-1]
        fields = ["prior_win_rate", "elo_rating"]
        raw = differences(subset, history, fields)
        self.assertTrue(raw.prior_win_rate.isna().all())
        history["smoothed_prior_win_rate"] = history["prior_win_rate"].fillna(0.5)
        x = differences(subset, history, fields)
        expected = pd.DataFrame({"prior_win_rate": [0.2, -0.1], "elo_rating": [50., 50.]}, index=[1, 0])
        pd.testing.assert_frame_equal(x, expected)
        swapped = subset.rename(columns={"a_id": "b_id", "b_id": "a_id"})
        pd.testing.assert_frame_equal(differences(swapped, history, fields), -x)
        with self.assertRaisesRegex(ValueError, "Missing exact"):
            differences(subset, history.iloc[1:], fields)

    def test_missing_even_on_non_decisive_days(self):
        self.connection.exec_driver_sql("DELETE FROM feature_snapshots WHERE as_of_date='2025-02-01'")
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            load_development(self.connection)

    def test_reject_same_day_data(self):
        self.connection.exec_driver_sql("UPDATE feature_snapshots SET data_through=as_of_date")
        with self.assertRaisesRegex(ValueError, "before"):
            load_development(self.connection)
