import unittest

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from explanations import LABELS, explain
from production_config import MODEL_PATH
from training.adjusted_experiments import EXPANDED
from training.baseline import make_pipeline


class ExplanationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x = np.random.default_rng(7).normal(size=(50, len(EXPANDED)))
        data = pd.DataFrame(np.vstack([x, -x]), columns=EXPANDED)
        target = data.age_years.gt(data.reach_inches).astype(int)
        cls.model = make_pipeline().fit(data, target)
        cls.features = data.iloc[0].to_dict()
        cls.features["height_inches"] = None
        cls.features["prior_win_rate"] = np.nan

    def test_all_terms_reconstruct_prediction(self):
        result = explain(self.model, dict(reversed(self.features.items())))
        terms = result["contributions"]
        self.assertCountEqual([item["feature"] for item in terms], EXPANDED)
        self.assertCountEqual([item["label"] for item in terms], LABELS.values())
        imputed = [item["feature"] for item in terms if item["imputed"]]
        self.assertCountEqual(imputed, ["height_inches", "prior_win_rate"])

        strengths = [abs(item["log_odds"]) for item in terms]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        log_odds = result["intercept"] + sum(item["log_odds"] for item in terms)
        x = pd.DataFrame([self.features], columns=EXPANDED, dtype=float)
        self.assertAlmostEqual(expit(log_odds), self.model.predict_proba(x)[0, 1], places=12)

    def test_swapping_reverses_signed_terms(self):
        swapped = {key: -value if value is not None else None for key, value in self.features.items()}
        reverse = explain(self.model, swapped)
        flipped = {item["feature"]: item["log_odds"] for item in reverse["contributions"]}
        for item in explain(self.model, self.features)["contributions"]:
            self.assertAlmostEqual(item["log_odds"], -flipped[item["feature"]], places=12)

    def test_rejects_missing_and_extra_keys(self):
        with self.assertRaises(ValueError):
            explain(self.model, {})
        with self.assertRaises(ValueError):
            explain(self.model, {**self.features, "extra": 1})

    @unittest.skipUnless(MODEL_PATH.exists(), "Build the release model first")
    def test_production_calibration_included_once(self):
        model = joblib.load(MODEL_PATH)
        for multiplier in (1, -1):
            features = {k: None if v is None else multiplier * v for k, v in self.features.items()}
            row = pd.DataFrame([features], columns=EXPANDED, dtype=float)
            explanation = explain(model, features)
            logit = explanation["intercept"] + sum(x["log_odds"] for x in explanation["contributions"])
            self.assertAlmostEqual(expit(logit), model.predict_proba(row)[0, 1], places=12)
