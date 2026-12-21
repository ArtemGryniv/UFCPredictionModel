import unittest

import numpy as np
import pandas as pd

from training.performance import TOTALS, performance_rates
from training.smoothing import RateSmoother


def snapshot(fighter, day, **changes):
    row = dict.fromkeys(TOTALS, 0)
    row.update(
        fighter_id=fighter, as_of_date=day, prior_fights=0, prior_wins=0,
        last_3_wins=0, last_5_wins=0, last_3_sig_landed=0, last_3_sig_absorbed=0,
        last_3_stats_seconds=0, last_3_takedowns_faced=0, last_3_takedowns_conceded=0,
        ko_wins=0, ko_losses=0, submission_wins=0, submission_losses=0,
    )
    row.update(changes)
    if row["takedowns_attempted"] and not row["stats_seconds"]:
        row["stats_seconds"] = 300
    if row["stats_seconds"]:
        row["prior_appearances"] = max(1, row["prior_fights"])
        row["fight_seconds"] = row["stats_seconds"]
    return row


class SmoothingTests(unittest.TestCase):
    def setUp(self):
        self.training = pd.DataFrame([
            snapshot(1, "2023-01-01", takedowns_landed=1, takedowns_attempted=1),
            snapshot(1, "2024-01-01", takedowns_landed=2, takedowns_attempted=6),
            snapshot(2, "2024-01-01", takedowns_landed=0, takedowns_attempted=2),
        ])
        self.cutoff = "2025-01-01"
        self.model = RateSmoother(takedown_attempts=6).fit(self.training, cutoff=self.cutoff)

    def test_replaces_cumulative_history_and_freezes_population(self):
        samples = pd.DataFrame([
            snapshot(3, "2025-01-01", takedowns_landed=2, takedowns_attempted=2),
            snapshot(3, "2025-01-02", takedowns_landed=100000, takedowns_attempted=100000),
            snapshot(4, "2026-01-01"),
        ], index=[40, 6, 8])
        samples["elo_rating"] = 1500
        samples["takedown_accuracy"] = [1, 1, np.nan]
        original = samples.copy()
        result = self.model.transform(samples)
        accuracy = result["smoothed_takedown_accuracy"]
        self.assertEqual(accuracy[40], (2 + 6 * 0.25) / 8)
        self.assertAlmostEqual(accuracy[6], 1, places=4)
        self.assertEqual(accuracy[8], 2 / 8)
        self.assertEqual(len(result.filter(regex="^smoothed_").columns), 28)
        pd.testing.assert_frame_equal(result[original.columns], original)
        pd.testing.assert_frame_equal(samples, original)

    def test_training_priors_never_look_ahead(self):
        early = pd.DataFrame([snapshot(3, "2022-01-01"), snapshot(3, "2023-01-01")])
        observed = self.model.transform(early)["smoothed_takedown_accuracy"]
        self.assertTrue(pd.isna(observed[0]))
        self.assertEqual(observed[1], 1)
        shuffled = RateSmoother().fit(self.training.iloc[::-1], cutoff=self.cutoff)
        pd.testing.assert_frame_equal(shuffled.priors_, self.model.priors_)

    def test_missing_and_unobserved_statistics(self):
        samples = pd.DataFrame([
            snapshot(3, self.cutoff, takedowns_landed=None, takedowns_attempted=4),
            snapshot(4, self.cutoff, control_seconds=0, control_measured_seconds=20),
        ])
        result = self.model.transform(samples)
        self.assertTrue(pd.isna(result.loc[0, "smoothed_takedown_accuracy"]))
        self.assertTrue(pd.isna(result.loc[0, "smoothed_control_fraction"]))
        self.assertEqual(result.loc[1, "smoothed_control_fraction"], 0)

    def test_time_defense_recent_and_finish_exposures(self):
        data = pd.DataFrame([snapshot(
            1, "2024-01-01", prior_fights=6, prior_wins=4, last_3_wins=2, last_5_wins=3,
            ko_wins=1, submission_wins=2, stats_seconds=60, sig_strikes_landed=6,
            sig_strikes_attempted=12, sig_strikes_faced=20, sig_strikes_absorbed=10,
            control_seconds=10, control_measured_seconds=40, opponent_control_seconds=20,
        )])
        samples = pd.DataFrame([snapshot(
            2, self.cutoff, prior_fights=1, prior_wins=1, last_3_wins=1, last_5_wins=1,
            ko_wins=1, stats_seconds=120, sig_strikes_landed=3, sig_strikes_attempted=6,
            sig_strikes_faced=10, sig_strikes_absorbed=2,
        )])
        model = RateSmoother(seconds=60, fights=1, strike_attempts=10)
        result = model.fit(data, cutoff=self.cutoff).transform(samples).iloc[0]
        self.assertEqual(result.smoothed_control_fraction, 0.25)
        self.assertEqual(result.smoothed_control_differential, -0.25)
        self.assertEqual(result.smoothed_sig_strike_defense, (8 + 5) / 20)
        self.assertEqual(result.smoothed_sig_strike_differential, (60 - 240) / 180)
        self.assertEqual(result.smoothed_last_3_win_rate, (1 + 2 / 3) / 2)
        self.assertEqual(result.smoothed_last_5_win_rate, (1 + 3 / 5) / 2)
        self.assertEqual(result.smoothed_finish_rate, 0.75)

    def test_zero_strength_reproduces_performance_rates(self):
        data = pd.DataFrame([snapshot(
            1, "2024-01-01", stats_seconds=240, sig_strikes_landed=2, sig_strikes_attempted=5,
            sig_strikes_absorbed=8, sig_strikes_faced=11, takedowns_landed=2,
            takedowns_attempted=2, control_measured_seconds=120, control_seconds=50,
        ), snapshot(2, "2024-01-02")])
        model = RateSmoother(fights=0, seconds=0, strike_attempts=0, takedown_attempts=0)
        result = model.fit(data, cutoff=self.cutoff).transform(data)
        raw = performance_rates(data).drop(columns=["fighter_id", "as_of_date"])
        for name in raw:
            np.testing.assert_allclose(result["smoothed_" + name], raw[name], equal_nan=True)

    def test_invalid_training_data_and_configuration(self):
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.model.fit(self.training, cutoff=pd.NaT)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.model.fit(self.training, cutoff="2024-01-01")
        with self.assertRaisesRegex(ValueError, "holdout"):
            self.model.fit(self.training, cutoff="2026-01-02")
        with self.assertRaisesRegex(ValueError, "unique"):
            self.model.fit(pd.concat([self.training, self.training]), cutoff=self.cutoff)
        with self.assertRaisesRegex(ValueError, "fit"):
            RateSmoother().transform(self.training)
        for kwargs in [{"seconds": -1}, {"fights": np.inf}, {"unknown": 1}]:
            with self.assertRaises(ValueError):
                RateSmoother(**kwargs)
