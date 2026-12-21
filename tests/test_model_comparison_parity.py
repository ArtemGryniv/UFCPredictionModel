"""Recalculate model-comparison scores directly from the saved paired predictions."""
import json
import unittest

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from model_config import PROJECT_ROOT


OUTPUT = PROJECT_ROOT / "artifacts" / "phase6-comparison"
REFERENCE = PROJECT_ROOT / "artifacts" / "phase6-experiments" / "predictions.csv"
WIDTHS = {"M01": 40, "M02": 40, "M03": 80, "M04": 120, "M05": 40, "M06": 80, "M07": 120}
YEARS = list(range(2019, 2026))


def independent_scores(frame, key):
    truth = frame.TARGET.to_numpy()
    labels = np.concatenate([truth, 1 - truth])
    probabilities = np.concatenate([frame[key], frame[key + "_reverse"]])
    correct = (probabilities >= 0.5) == labels
    confidence = np.where(labels == 1, probabilities, 1 - probabilities)

    # AUC equals the positive class's rank sum above its minimum, normalized
    # by the number of positive-negative pairs. Mirroring balances classes.
    n = len(frame)
    rank_sum = rankdata(probabilities)[labels == 1].sum()
    scores = {
        "accuracy": correct.mean(),
        "log_loss": -np.log(confidence.clip(np.finfo(float).eps, 1)).mean(),
        "brier_score": np.mean((probabilities - labels) ** 2),
        "roc_auc": (rank_sum - n * (n + 1) / 2) / (n * n),
    }
    return scores, correct.reshape(2, n).sum(axis=0)


@unittest.skipUnless(OUTPUT.exists(), "Generate the phase 6 model comparison first.")
class ModelComparisonParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((OUTPUT / "results.json").read_text())
        cls.rows = pd.read_csv(OUTPUT / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
        cls.pairs = pd.read_csv(OUTPUT / "comparisons.csv")

    def test_development_coverage_and_logistic_reference(self):
        rows = self.rows
        self.assertEqual(self.report["reference"], "E068")
        self.assertEqual(self.report["validation_fights"], 3485)
        self.assertEqual(len(rows), 3485)
        self.assertTrue(rows.URL.is_unique)
        self.assertFalse(rows.isna().any().any())
        self.assertTrue(rows.TARGET.isin([0, 1]).all())
        self.assertEqual(sorted(rows.DATE.dt.year.unique()), YEARS)
        self.assertLess(rows.DATE.max(), pd.Timestamp("2026-01-01"))

        common = ["URL", "DATE", "TARGET"]
        original = pd.read_csv(
            REFERENCE, usecols=common + ["E068", "E068_reverse"],
            parse_dates=["DATE"], float_precision="round_trip",
        )
        pd.testing.assert_frame_equal(rows[common], original[common], check_dtype=False)
        for suffix in ("", "_reverse"):
            np.testing.assert_allclose(rows["M01" + suffix], original["E068" + suffix], atol=1e-10, rtol=0)

    def test_probability_symmetry_metrics_and_training_gaps(self):
        trials = self.report["experiments"]
        self.assertCountEqual([trial["id"] for trial in trials], WIDTHS.keys())
        for trial in trials:
            key = trial["id"]
            with self.subTest(model=key):
                for column in (key, key + "_reverse"):
                    self.assertTrue(self.rows[column].between(0, 1).all())
                np.testing.assert_allclose(self.rows[key] + self.rows[key + "_reverse"], 1, atol=1e-8, rtol=0)
                pooled, _ = independent_scores(self.rows, key)
                for metric, score in pooled.items():
                    self.assertAlmostEqual(trial[metric], score, places=10, msg=metric)

                self.assertEqual([fold["year"] for fold in trial["yearly"]], YEARS)
                previous = 4868
                for fold in trial["yearly"]:
                    sample = self.rows.loc[self.rows.DATE.dt.year == fold["year"]]
                    self.assertEqual(fold["features"], WIDTHS[key])
                    self.assertEqual(fold["validation_fights"], len(sample))
                    self.assertEqual(fold["training_fights"], previous)
                    previous += len(sample)
                    measured, _ = independent_scores(sample, key)
                    for metric, score in measured.items():
                        self.assertAlmostEqual(fold[metric], score, places=10, msg=metric)
                        expected = fold["train_" + metric] - score
                        self.assertAlmostEqual(fold["gap_" + metric], expected, places=10, msg=metric)

    def test_paired_differences_count_each_bout_once(self):
        self.assertCountEqual(self.pairs.candidate, list(WIDTHS)[1:])
        reference, base_hits = independent_scores(self.rows, "M01")
        for pair in self.pairs.itertuples(index=False):
            with self.subTest(candidate=pair.candidate):
                self.assertEqual(pair.reference, "M01")
                scores, hits = independent_scores(self.rows, pair.candidate)
                self.assertEqual(pair.excluded, np.count_nonzero((base_hits == 1) | (hits == 1)))
                self.assertEqual(pair.wins, np.count_nonzero((base_hits == 0) & (hits == 2)))
                self.assertEqual(pair.losses, np.count_nonzero((base_hits == 2) & (hits == 0)))
                for metric in ("accuracy", "log_loss", "brier_score"):
                    self.assertAlmostEqual(getattr(pair, metric), scores[metric] - reference[metric], places=10)
