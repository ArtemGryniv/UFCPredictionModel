import unittest
from datetime import date
from unittest.mock import patch

import pandas as pd

from database.models import EXPANDED_VERSION, FeatureSnapshot
from snapshots.generate import generate_snapshots
from training.expanded_snapshots import generate_expanded_snapshots
from training.performance import KEYS

if __package__:
    from .test_form import fight
else:
    from test_form import fight


class ExpandedSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.profiles = pd.DataFrame({
            "FIGHTER_KEY": [1, 2, 3],
            "DOB": pd.to_datetime(["1990-01-01", None, "1994-02-02"]),
            "HEIGHT_IN": [72, None, 69],
            "REACH_IN": [74, None, 70],
        })
        self.bouts = pd.DataFrame([
            fight(1, fighter_id=1, opponent_id=2, sig_strikes_landed=5),
            fight(1, "LOSS", fighter_id=2, opponent_id=1, sig_strikes_absorbed=5),
            fight(2, "DRAW", fighter_id=3, opponent_id=1),
            fight(2, "DRAW", fighter_id=1, opponent_id=3),
        ])

    def test_writable_columns_and_v1_parity(self):
        snapshots = generate_expanded_snapshots(self.profiles, self.bouts.iloc[::-1])
        writable = {
            column.name for column in FeatureSnapshot.__table__.columns
            if column.computed is None and column.name != "created_at"
        }
        self.assertEqual(set(snapshots), writable)
        self.assertFalse(snapshots.duplicated(KEYS).any())
        self.assertTrue(snapshots.feature_version.eq(EXPANDED_VERSION).all())

        appearances = pd.DataFrame({
            "FIGHTER_KEY": self.bouts.fighter_id,
            "DATE": self.bouts.event_date,
            "WIN": self.bouts.result.eq("WIN").astype(int),
            "DECISIVE": self.bouts.result.isin(["WIN", "LOSS"]).astype(int),
        })
        historical, latest = generate_snapshots(self.profiles, appearances)
        actual = {(r["fighter_id"], r["as_of_date"]): r for r in snapshots.to_dict("records")}
        self.assertEqual(len(actual), len(historical) + len(latest))
        for original in historical + latest:
            row = actual[original["fighter_id"], original["as_of_date"]]
            for name, value in original.items():
                if name != "feature_version":
                    self.assertEqual(row[name], value, name)

        second_day = actual[1, date(2021, 1, 3)]
        self.assertEqual(second_day["elo_rating"], 1516)
        self.assertEqual(second_day["sig_strikes_landed"], 5)
        self.assertEqual(second_day["ko_wins"], 1)
        self.assertIsInstance(second_day["days_since_last_fight"], int)

    def test_explicit_cutoff_excludes_future_debutants(self):
        cutoff = date(2021, 1, 3)
        snapshots = generate_expanded_snapshots(self.profiles, self.bouts, as_of=cutoff)
        self.assertEqual(snapshots.fighter_id.tolist(), [1, 1, 2, 2])
        self.assertEqual(snapshots.as_of_date.max(), cutoff)
        self.assertTrue((snapshots.data_through < snapshots.as_of_date).all())
        future = generate_expanded_snapshots(self.profiles, self.bouts, as_of=date(2021, 2, 1))
        self.assertEqual(future.iloc[-1].days_since_last_fight, 29)

    def test_incomplete_history_and_invalid_cutoffs(self):
        with self.assertRaisesRegex(ValueError, "Missing fighter"):
            generate_expanded_snapshots(self.profiles.iloc[:2], self.bouts)
        with self.assertRaisesRegex(ValueError, "No bouts"):
            generate_expanded_snapshots(self.profiles, self.bouts, as_of="2021-01-02")
        with self.assertRaisesRegex(ValueError, "Invalid cutoff"):
            generate_expanded_snapshots(self.profiles, self.bouts, as_of=pd.NaT)
        with patch("training.expanded_snapshots.build_elo_history") as elo:
            elo.return_value = pd.DataFrame({"fighter_id": [1], "as_of_date": [pd.Timestamp("2021-01-02")],
                                             "elo_rating": [1500]})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                generate_expanded_snapshots(self.profiles, self.bouts)
