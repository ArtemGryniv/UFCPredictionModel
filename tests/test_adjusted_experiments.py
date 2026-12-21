import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from tests.test_adjusted_history import PRIOR, FOCUS, NEXT
from training.adjusted_experiments import OUTPUT, REFERENCE, TRIALS
from training.adjusted_history import SPECS, build_adjusted_history
from training.performance import build_performance_history


class AdjustedInputTests(unittest.TestCase):
    def test_feature_sets(self):
        widths = [len(set(fields)) for _, fields in TRIALS.values()]
        self.assertEqual(widths, [40, 45, 43, 48, 40])
        baseline = set(TRIALS["T01"][1])
        replacement = set(TRIALS["A04"][1])
        self.assertEqual(baseline - replacement, set(SPECS))
        self.assertEqual(replacement - baseline, {"adjusted_" + name for name in SPECS})

    def test_invalid_history(self):
        bouts = pd.DataFrame(PRIOR + FOCUS + NEXT)
        history = build_performance_history(bouts)
        with self.assertRaisesRegex(ValueError, "Missing pre-fight"):
            build_adjusted_history(bouts, history.iloc[1:])
        with self.assertRaisesRegex(ValueError, "current or later"):
            build_adjusted_history(bouts, history.assign(data_through=history.as_of_date))
        with self.assertRaisesRegex(ValueError, "Holdout"):
            build_adjusted_history(bouts.assign(event_date=pd.Timestamp("2026-01-01")), history)


@unittest.skipUnless((OUTPUT / "results.json").exists(), "Run training.adjusted_experiments first")
class AdjustedReportTests(unittest.TestCase):
    def test_recalculate_scores_and_deltas(self):
        def read(folder):
            return pd.read_csv(folder / "predictions.csv", float_precision="round_trip")

        predictions = read(OUTPUT)
        original = read(REFERENCE)
        pd.testing.assert_frame_equal(predictions.iloc[:, :3], original.iloc[:, :3])
        for column in ("T01", "T01_reverse"):
            np.testing.assert_allclose(predictions[column], original[column], rtol=0, atol=1e-10)
        self.assertEqual(predictions.URL.nunique(), 3485)
        self.assertLess(predictions.DATE.max(), "2026-01-01")
        report = json.loads((OUTPUT / "results.json").read_text())
        pairs = pd.read_csv(OUTPUT / "comparisons.csv").set_index("candidate")
        summary = pd.read_csv(OUTPUT / "summary.csv").set_index("id")
        self.assertEqual(list(summary.index), list(TRIALS))
        for trial in report["experiments"]:
            name = trial["id"]
            self.assertEqual([fold["C"] for fold in trial["yearly"]], [0.03, 0.01, 0.01] + [0.003] * 4)
            p = np.r_[predictions[name], predictions[name + "_reverse"]]
            y = np.r_[predictions.TARGET, 1 - predictions.TARGET]
            n = len(predictions)
            np.testing.assert_allclose(p[:n] + p[n:], 1, rtol=0, atol=1e-8)
            scores = {
                "accuracy": np.mean((p >= 0.5) == y),
                "log_loss": -np.log(np.where(y == 1, p, 1 - p)).mean(),
                "brier_score": np.mean((p - y) ** 2),
                "roc_auc": (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / n**2,
            }
            for metric, value in scores.items():
                self.assertAlmostEqual(value, summary.loc[name, metric])
                if name != "T01" and metric != "roc_auc":
                    self.assertAlmostEqual(value - summary.loc["T01", metric], pairs.loc[name, metric])
