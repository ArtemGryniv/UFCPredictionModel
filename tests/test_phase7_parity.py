"""Rebuild Phase 7 decisions and scores independently from saved predictions."""
import hashlib
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

from model_config import PROJECT_ROOT


ARTIFACTS = PROJECT_ROOT / "artifacts"
SELECTION = ARTIFACTS / "phase7-selection"
ADJUSTED = ARTIFACTS / "phase6-adjusted"
KEYS = ["URL", "DATE", "TARGET"]
GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]


def read_csv(path):
    return pd.read_csv(path, parse_dates=["DATE"], float_precision="round_trip")


def scores(truth, forward, reverse):
    n = len(truth)
    p = np.r_[forward, reverse]
    y = np.r_[truth, 1 - truth]
    np.testing.assert_allclose(forward + reverse, 1, rtol=0, atol=1e-8)
    rank_sum = rankdata(p)[y == 1].sum()
    return {
        "accuracy": np.mean((p >= 0.5) == y),
        "log_loss": -np.log(np.where(y == 1, p, 1 - p)).mean(),
        "brier_score": ((p - y)**2).mean(),
        "roc_auc": (rank_sum - n * (n + 1) / 2) / n**2,
    }


def best_c(rows):
    losses = {}
    for c in GRID:
        p = rows[f"C{c:g}"].to_numpy()
        losses[c] = -np.log(np.where(rows.TARGET == 1, p, 1 - p)).mean()
    return min(losses, key=losses.get)


@unittest.skipUnless((SELECTION / "selection.json").exists(), "Generate Phase 7 selection first")
class SelectionParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((SELECTION / "selection.json").read_text())
        cls.candidates = read_csv(SELECTION / "candidates.csv")
        cls.predictions = read_csv(SELECTION / "predictions.csv")
        cls.yearly = pd.read_csv(SELECTION / "yearly_metrics.csv")
        cls.summary = pd.read_csv(SELECTION / "summary.csv").set_index("method")

    def test_same_development_fights_and_48_features(self):
        previous = json.loads((ADJUSTED / "results.json").read_text())
        baseline = next(t for t in previous["experiments"] if t["id"] == "A03")
        self.assertEqual(self.config["fight_hash"], previous["fight_hash"])
        self.assertEqual(self.config["feature_order"], baseline["fields"])
        self.assertEqual(sorted(self.config["grid"]), GRID)
        self.assertTrue(self.candidates.URL.is_unique)
        self.assertTrue(self.candidates.TARGET.isin([0, 1]).all())
        self.assertEqual(sorted(self.candidates.DATE.dt.year.unique()), list(range(2016, 2026)))
        validation = self.candidates[self.candidates.DATE.dt.year >= 2019].reset_index(drop=True)
        saved = read_csv(ADJUSTED / "predictions.csv")
        for table in (validation, self.predictions):
            pd.testing.assert_frame_equal(table[KEYS], saved[KEYS], check_dtype=False)
        for fold in baseline["yearly"]:
            mask = validation.DATE.dt.year == fold["year"]
            np.testing.assert_allclose(validation.loc[mask, f"C{fold['C']:g}"], saved.loc[mask, "A03"],
                                       atol=1e-9, rtol=0)

    def check_temperature(self, rows, c, scale):
        # Convex logistic loss has zero derivative at the fitted positive slope.
        self.assertGreater(scale, 0)
        z = logit(rows[f"C{c:g}"].to_numpy())
        gradient = np.mean(z * (expit(scale * z) - rows.TARGET.to_numpy()))
        self.assertAlmostEqual(gradient, 0, delta=1e-6)

    def test_each_annual_choice_uses_earlier_predictions_only(self):
        self.assertEqual(len(self.yearly), 14)
        for year in range(2019, 2026):
            earlier = self.candidates[self.candidates.DATE.dt.year < year]
            c = best_c(earlier)
            raw = self.candidates.loc[self.candidates.DATE.dt.year == year, f"C{c:g}"].to_numpy()
            current = self.predictions[self.predictions.DATE.dt.year == year]
            annual = self.yearly[self.yearly.year == year].set_index("method")
            self.assertCountEqual(annual.index, ["raw", "scaled"])
            scale = annual.loc["scaled", "scale"]
            self.check_temperature(earlier, c, scale)
            for key, values in [("raw", raw), ("scaled", expit(scale * logit(raw)))]:
                self.assertEqual(annual.loc[key, "C"], c)
                self.assertEqual(annual.loc[key, "validation_fights"], len(current))
                np.testing.assert_allclose(current[key], values, rtol=0, atol=1e-9)
                measured = scores(current.TARGET, current[key], current[key + "_reverse"])
                for metric, value in measured.items():
                    self.assertAlmostEqual(annual.loc[key, metric], value, places=9)

    def test_final_settings_minimize_development_loss(self):
        rows = self.predictions
        losses = {}
        for key in ("raw", "scaled"):
            measured = scores(rows.TARGET, rows[key], rows[key + "_reverse"])
            for metric, value in measured.items():
                self.assertAlmostEqual(self.summary.loc[key, metric], value, places=9)
            losses[key] = measured["log_loss"]
        choice = min(losses, key=losses.get)
        self.assertEqual(self.config["calibration"], choice)
        c = best_c(self.candidates)
        self.assertEqual(self.config["C"], c)
        if choice == "scaled":
            self.check_temperature(self.candidates, c, self.config["scale"])
        else:
            self.assertEqual(self.config["scale"], 1)


PRODUCTION = ARTIFACTS / "phase7-v1"


@unittest.skipUnless((PRODUCTION / "metadata.json").exists(), "Generate the frozen release first")
class HoldoutParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = json.loads((PRODUCTION / "metadata.json").read_text())
        cls.predictions = read_csv(PRODUCTION / "predictions.csv")

    def test_frozen_release_matches_selection(self):
        selection = (SELECTION / "selection.json").read_bytes()
        config = json.loads(selection)
        frozen = self.metadata["selection"]
        self.assertEqual(frozen["sha256"], hashlib.sha256(selection).hexdigest())
        for name in ("C", "scale"):
            self.assertEqual(frozen[name], config[name])
        artifact = PRODUCTION / "pipeline.joblib"
        self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(), self.metadata["artifact"]["sha256"])
        pipeline = joblib.load(artifact)
        self.assertEqual(pipeline["classifier"].C, config["C"])
        self.assertEqual(pipeline.feature_names_in_.tolist(), config["feature_order"])
        self.assertEqual(pipeline["scaler"].n_samples_seen_, 2 * config["development_fights"])
        self.assertEqual(self.metadata["feature_order"], config["feature_order"])

    def test_disjoint_holdout_and_development_dates(self):
        test = self.predictions
        development = read_csv(SELECTION / "candidates.csv")
        self.assertTrue(test.URL.is_unique)
        self.assertFalse(test.URL.isin(development.URL).any())
        self.assertTrue(test.DATE.dt.year.eq(2026).all())
        self.assertTrue(test.TARGET.isin([0, 1]).all())
        self.assertFalse(test.isna().any().any())
        split = self.metadata["split"]
        self.assertEqual(split["cutoff_date"], "2026-01-01")
        self.assertLess(split["train"]["end"], split["cutoff_date"])
        self.assertEqual(split["test"]["start"], test.DATE.min().date().isoformat())
        self.assertEqual(split["test"]["end"], test.DATE.max().date().isoformat())
        self.assertEqual(split["test"]["distinct_fights"], len(test))

    def test_reconstruct_holdout_scores_and_calibration(self):
        test = self.predictions
        reported = self.metadata["evaluation"]
        self.assertEqual(reported["evaluation_rows"], 2 * len(test))
        for key, observed in scores(test.TARGET, test.forward, test.reverse).items():
            self.assertAlmostEqual(reported[key], observed, places=10)
        p = np.r_[test.forward, test.reverse]
        y = np.r_[test.TARGET, 1 - test.TARGET]
        assigned = np.zeros(len(p), dtype=int)
        for band in reported["calibration"]:
            mask = (p >= band["lower_bound"]) & (p < band["upper_bound"])
            assigned += mask
            self.assertEqual(mask.sum(), band["evaluation_rows"])
            self.assertAlmostEqual(p[mask].mean(), band["mean_prediction"])
            self.assertAlmostEqual(y[mask].mean(), band["observed_win_rate"])
        self.assertTrue((assigned == 1).all())
