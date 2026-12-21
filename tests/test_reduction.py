import unittest

import numpy as np
import pandas as pd

from training.baseline import make_pipeline
from training.reduction import correlations, pipeline


class ReductionTests(unittest.TestCase):
    def setUp(self):
        self.features = pd.DataFrame({
            "first": [-3, -2, -1, 1, 2, 3],
            "second": [30, 20, 10, -10, -20, -30],
            "third": [-3, -1, np.nan, 0, 3, 1],
        })
        self.labels = [0, 1, 0, 1, 0, 1]

    def test_baseline_parity_and_independent_estimators(self):
        baseline = make_pipeline().fit(self.features, self.labels)
        model = pipeline().fit(self.features, self.labels)
        np.testing.assert_allclose(model.predict_proba(self.features), baseline.predict_proba(self.features))
        fresh = pipeline(C=0.3)
        self.assertFalse(hasattr(fresh.named_steps["scaler"], "mean_"))
        self.assertEqual(fresh.named_steps["classifier"].C, 0.3)
        self.assertEqual(model.named_steps["classifier"].C, 1.0)

    def test_pca_follows_scaling_and_meets_variance_target(self):
        model = pipeline(C=0.5, variance=0.95).fit(self.features, self.labels)
        self.assertEqual(list(model.named_steps), ["imputer", "scaler", "pca", "classifier"])
        pca = model.named_steps["pca"]
        self.assertEqual(pca.svd_solver, "full")
        self.assertEqual(pca.n_components_, 2)
        self.assertGreaterEqual(pca.explained_variance_ratio_.sum(), 0.95)
        self.assertLess(pca.explained_variance_ratio_[0], 0.95)
        self.assertEqual(model.named_steps["classifier"].C, 0.5)
        self.assertTrue(np.isfinite(model.predict_proba(self.features)).all())

    def test_invalid_fraction(self):
        for variance in (0, 1, -0.2, 2, np.nan):
            with self.assertRaises(ValueError):
                pipeline(variance=variance)

    def test_distinct_pairs_sorted_by_absolute_correlation(self):
        data = self.features.assign(constant=2, weak=[1, -1, 1, -1, 1, -1], missing=np.nan)
        pairs = correlations(data)
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0], {"first": "first", "second": "second", "correlation": -1.0})
        others = {(row["first"], row["second"]): row["correlation"] for row in pairs[1:]}
        self.assertGreater(others["first", "third"], 0.7)
        self.assertLess(others["second", "third"], -0.7)
        self.assertEqual(correlations(data[["constant", "missing"]]), [])
