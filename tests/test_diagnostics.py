import unittest

import numpy as np
import pandas as pd

from training.diagnostics import bootstrap, check_predictions, comparisons, holm, mcnemar
from training.experiments import evaluate


class DiagnosticsTests(unittest.TestCase):
    def test_exact_discordance_and_holm_order(self):
        self.assertEqual(mcnemar(0, 0), 1)
        self.assertEqual(mcnemar(6, 0), 0.03125)
        self.assertEqual(mcnemar(0, 6), mcnemar(6, 0))
        np.testing.assert_allclose(holm([0.03, 0.01, 0.02, 0.99]), [0.06, 0.04, 0.06, 0.99])

    def test_bootstrap_keeps_days_and_years_together(self):
        dates = pd.to_datetime(["2019-01-01", "2019-01-01", "2020-02-01"])
        values = np.array([[0, 1], [1, 0], [1, 1]])
        result = bootstrap(dates, values, draws=100)
        np.testing.assert_allclose(result, np.full((100, 2), 2 / 3))

    def test_pairing_keeps_one_vote_per_bout_and_excludes_ambiguous_hits(self):
        frame = pd.DataFrame({
            "URL": ["a", "b", "c"], "DATE": pd.to_datetime(["2020-01-01"] * 3), "TARGET": [1, 0, 1],
        })
        for key in ["E001", "E002", "E066", "E067", "E068"]:
            frame[key] = [0.2, 0.2, 0.75] if key == "E001" else [0.8, 0.2, 0.5]
            frame[key + "_reverse"] = 1 - frame[key]
        results = comparisons(frame)
        first = results.iloc[0]
        self.assertEqual((first.wins, first.losses, first.excluded), (1, 0, 1))
        self.assertAlmostEqual(first.accuracy, 0.5 / 3)
        self.assertAlmostEqual(first.accuracy_low, first.accuracy_high)
        self.assertEqual(results.iloc[-1].p, 1)

    def test_training_gaps_replay_and_invalid_predictions(self):
        train = pd.DataFrame({"x": [-2, -1, 1, 2], "TARGET": [0, 0, 1, 1]})
        valid = pd.DataFrame({"URL": ["a", "b"], "x": [1, 2], "TARGET": [0, 1]})
        pairs = []
        trial = evaluate([(2020, train, valid)], ["x"], out_of_fold=pairs)
        trial["id"] = "E001"
        fold = trial["yearly"][0]
        self.assertEqual(fold["train_accuracy"], 1)
        self.assertEqual(fold["gap_accuracy"], 0.5)
        self.assertLess(fold["gap_log_loss"], 0)
        report = {"experiments": [trial], "validation_fights": 2}
        frame = valid[["URL", "TARGET"]].copy()
        frame.insert(1, "DATE", pd.Timestamp("2020-01-01"))
        frame[["E001", "E001_reverse"]] = pairs[0].to_numpy()
        check_predictions(frame, report)
        for bad in [frame.assign(URL="duplicate"), frame.assign(DATE=pd.Timestamp("2026-01-01")),
                    frame.assign(E001=1.5), frame.assign(E001=np.nan)]:
            with self.assertRaises(ValueError):
                check_predictions(bad, report)
