import unittest

import numpy as np
import pandas as pd

from training.performance import CONTROL, GRAPPLING, STRIKING
from training.recency import TRENDS, UNITS, blend_rates, build_recency_history
from training.recency_experiments import OUTPUT, REFERENCE, configurations


def appearance(number, day, result, hits, attempts, seconds=300):
    row = dict.fromkeys(STRIKING + GRAPPLING + CONTROL, 0)
    row.update(fighter_id=1, bout_id=number, event_date=pd.Timestamp("2015-01-01") + pd.Timedelta(days=day),
               result=result, sig_strikes_landed=hits, sig_strikes_attempted=attempts,
               stats_seconds=seconds, fight_seconds=300, control_measured_seconds=seconds)
    return row


class RecencyTests(unittest.TestCase):
    def setUp(self):
        self.bouts = pd.DataFrame([
            appearance(1, 0, "LOSS", 1, 4),
            appearance(2, 365, "WIN", 6, 8),
            appearance(3, 730, "DRAW", 0, 0),
        ])

    def test_weighted_counts_and_shrinkage(self):
        history = build_recency_history(self.bouts)
        for name in UNITS:
            history["smoothed_" + name] = 0.5
        blended = blend_rates(history)
        for half in (1, 3):
            w = 2 ** (-365 / (365.25 * half))
            count = w*w + 6*w
            exposure = 4*w*w + 8*w
            self.assertAlmostEqual(history.loc[2, f"count_{half}_sig_strike_accuracy"], count)
            self.assertAlmostEqual(history.loc[2, f"support_{half}_sig_strike_accuracy"], exposure)
            field = f"recent_{half}_sig_strike_accuracy"
            self.assertAlmostEqual(blended.loc[2, field], (count + 50) / (exposure + 100))
            self.assertEqual(blended.loc[0, field], 0.5)

    def test_annual_slope_matches_two_point_regression(self):
        history = build_recency_history(self.bouts)
        self.assertTrue(history.loc[:1, list(TRENDS)].eq(0).all().all())
        t = 365 / 365.25
        w = 2 ** (-t / 3)
        a, b = 4*w*w, 8*w
        effective = a*b / (a+b)
        expected = effective * t * (0.75 - 0.25) / (effective * t**2 + 100)
        self.assertAlmostEqual(history.loc[2, "trend_sig_strike_accuracy"], expected)
        self.assertGreater(history.loc[2, "trend_prior_win_rate"], 0)
        self.assertEqual(history.loc[2, "trend_takedown_accuracy"], 0)

    def test_dates_and_fighters_are_isolated(self):
        original = build_recency_history(self.bouts)
        extras = pd.DataFrame([appearance(4, 730, "WIN", 50, 50), appearance(5, 800, "LOSS", 0, 10)])
        other = self.bouts.assign(fighter_id=2)
        rows = pd.concat([self.bouts, extras, other]).sample(frac=1, random_state=22)
        result = build_recency_history(rows)
        pd.testing.assert_frame_equal(original, result.iloc[:3])
        self.assertEqual(len(result), 7)

    def test_missing_measurements_and_no_contests(self):
        bouts = pd.DataFrame([appearance(1, 0, "NO_CONTEST", 0, 0, 0), appearance(2, 50, "WIN", 3, 5)])
        bouts.loc[0, STRIKING + GRAPPLING + CONTROL] = np.nan
        history = build_recency_history(bouts)
        self.assertTrue(history.iloc[:, 2:].eq(0).all().all())

    def test_reject_duplicate_and_holdout(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_recency_history(pd.concat([self.bouts, self.bouts]))
        with self.assertRaisesRegex(ValueError, "Holdout"):
            build_recency_history(self.bouts.assign(event_date="2026-01-01"))


@unittest.skipUnless((OUTPUT / "summary.csv").exists(), "Run training.recency_experiments first")
class ReportTests(unittest.TestCase):
    def test_matched_predictions_and_scores(self):
        def read(folder):
            return pd.read_csv(folder / "predictions.csv", float_precision="round_trip")

        predictions = read(OUTPUT)
        reference = read(REFERENCE)
        pd.testing.assert_frame_equal(predictions.iloc[:, :3], reference.iloc[:, :3])
        self.assertEqual(predictions.URL.nunique(), 3485)
        self.assertLess(predictions.DATE.max(), "2026-01-01")
        summary = pd.read_csv(OUTPUT / "summary.csv").set_index("id")
        paired = pd.read_csv(OUTPUT / "comparisons.csv").set_index("candidate")
        self.assertEqual(len(paired), 10)
        y = np.r_[predictions.TARGET, 1 - predictions.TARGET]
        for base in ("T01", "A03"):
            for column in (base, base + "_reverse"):
                np.testing.assert_allclose(predictions[column], reference[column], atol=1e-10, rtol=0)
            for key, _, fields in configurations(base):
                self.assertEqual(summary.loc[key, "inputs"], len(set(fields)))
                p = np.r_[predictions[key], predictions[key + "_reverse"]]
                np.testing.assert_allclose(predictions[key] + predictions[key + "_reverse"], 1, atol=1e-8, rtol=0)
                scores = {
                    "accuracy": np.mean((p >= 0.5) == y),
                    "log_loss": -np.log(np.where(y == 1, p, 1 - p)).mean(),
                    "brier_score": np.mean((p - y)**2),
                }
                for metric, value in scores.items():
                    self.assertAlmostEqual(summary.loc[key, metric], value)
                    if key != base:
                        self.assertEqual(paired.loc[key, "reference"], base)
                        self.assertAlmostEqual(paired.loc[key, metric], value - summary.loc[base, metric])
