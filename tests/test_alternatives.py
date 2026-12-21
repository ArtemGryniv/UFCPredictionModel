import json
import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from training.alternatives import GRID, OUTPUT, REFERENCE, make_model, screen
from training.ensembles import BASE, BLENDS, add_blends, blend, coefficients


class AlternativeTests(unittest.TestCase):
    def check_model(self, family):
        x = np.random.default_rng(42).normal(size=(120, 3))
        y = (x[:, 0] ** 2 > 0.5).astype(int)
        x[0, 1] = np.nan
        model = make_model(family, GRID[family][0]).fit(x, y)
        np.testing.assert_allclose(model["imputer"].statistics_, np.nanmedian(x, axis=0))
        probabilities = model.predict_proba(x)
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertGreater(probabilities[y == 1, 1].mean(), probabilities[y == 0, 1].mean())

    def test_gam(self):
        self.check_model("GAM")

    @unittest.skipUnless(find_spec("catboost"), "Install requirements-training.txt")
    def test_catboost(self):
        self.check_model("CatBoost")

    def test_holdout(self):
        for a, b in [(2026, 2025), (2025, 2026)]:
            with self.assertRaisesRegex(ValueError, "Holdout"):
                screen(pd.DataFrame({"DATE": [pd.Timestamp(a, 1, 1)]}),
                       pd.DataFrame({"as_of_date": [pd.Timestamp(b, 1, 1)]}))

    def test_blends_swap_and_current_year_isolation(self):
        rng = np.random.default_rng(5)
        x = rng.uniform(0.1, 0.9, size=(140, 3))
        y = (x[:, 0] > 0.5).astype(int)
        for method in BLENDS:
            weights = coefficients(method, x, y)
            np.testing.assert_allclose(blend(method, x, weights) + blend(method, 1 - x, weights), 1)
        frame = pd.DataFrame(x, columns=BASE)
        frame["TARGET"] = y
        frame["DATE"] = pd.to_datetime(np.repeat(np.arange(2019, 2026), 20), format="%Y")
        changed = frame.copy()
        changed.loc[changed.DATE.dt.year >= 2022, "TARGET"] ^= 1
        before, after = add_blends(frame), add_blends(changed)
        pd.testing.assert_frame_equal(before[before.year <= 2022], after[after.year <= 2022])
        np.testing.assert_allclose(frame.loc[:19, "Stack"], x[:20].mean(axis=1))


@unittest.skipUnless((OUTPUT / "results.json").exists(), "Generate the alternative model reports first")
class ReportTests(unittest.TestCase):
    def test_selection_and_base_predictions(self):
        candidates = pd.read_csv(OUTPUT / "candidates.csv", parse_dates=["DATE"])
        self.assertLess(candidates.DATE.max(), pd.Timestamp("2026-01-01"))
        search = pd.read_csv(OUTPUT / "search.csv")
        yearly = pd.read_csv(OUTPUT / "yearly_metrics.csv")
        pred = pd.read_csv(OUTPUT / "predictions.csv", parse_dates=["DATE"])
        self.assertEqual(len(search), 210)
        self.assertEqual(search.option.nunique(), 21)
        for family in BASE[1:]:
            for row in yearly[yearly.id == family].itertuples():
                prior = candidates[candidates.DATE.dt.year < row.year]
                losses = {}
                for key in search.loc[search.family == family, "option"].unique():
                    confidence = np.where(prior.TARGET == 1, prior[key], 1 - prior[key])
                    losses[key] = -np.log(confidence).mean()
                self.assertEqual(row.option, min(losses, key=losses.get))
                np.testing.assert_allclose(pred.loc[pred.DATE.dt.year == row.year, family],
                                           candidates.loc[candidates.DATE.dt.year == row.year, row.option])

    def test_all_scores_and_weights(self):
        pred = pd.read_csv(OUTPUT / "predictions.csv", float_precision="round_trip", parse_dates=["DATE"])
        ref = pd.read_csv(REFERENCE / "predictions.csv", float_precision="round_trip", parse_dates=["DATE"])
        pd.testing.assert_frame_equal(pred.iloc[:, :5], ref[pred.columns[:5]])
        self.assertEqual(pred.URL.nunique(), 3485)
        report = json.loads((OUTPUT / "results.json").read_text())
        self.assertEqual([t["id"] for t in report["experiments"]], BASE + BLENDS)
        for trial in report["experiments"]:
            name = trial["id"]
            np.testing.assert_allclose(pred[name] + pred[name + "_reverse"], 1, atol=1e-8, rtol=0)
            p = np.r_[pred[name], pred[name + "_reverse"]]
            y = np.r_[pred.TARGET, 1 - pred.TARGET]
            self.assertAlmostEqual(trial["accuracy"], ((p >= 0.5) == y).mean())
            self.assertAlmostEqual(trial["log_loss"], -np.log(np.where(y == 1, p, 1 - p)).mean())
            self.assertAlmostEqual(trial["brier_score"], np.mean((p - y) ** 2))
            n = len(pred)
            self.assertAlmostEqual(trial["roc_auc"], (rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / n**2)
        weights = pd.read_csv(OUTPUT / "weights.csv")
        self.assertEqual(len(weights), 21)
        for row in weights.itertuples():
            subset = pred[pred.DATE.dt.year == row.year]
            self.assertEqual(row.earlier_fights, (pred.DATE.dt.year < row.year).sum())
            w = np.array([getattr(row, key) for key in BASE])
            if row.applied != "Stack":
                self.assertAlmostEqual(w.sum(), 1)
                self.assertTrue((w >= 0).all())
            np.testing.assert_allclose(subset[row.method], blend(row.applied, subset[BASE].to_numpy(), w))
