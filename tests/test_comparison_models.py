import json
import os
import sys
import unittest
from importlib.util import find_spec

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from training.baseline import make_pipeline
from training.comparison_models import PARAMETERS, make_model


class ComparisonModelTests(unittest.TestCase):
    def check_pipeline(self, kind):
        model = make_model(kind)
        fresh = make_model(kind)
        self.assertIsNot(model, fresh)
        for name, step in model.steps:
            self.assertIsNot(step, fresh.named_steps[name])

        classifier = model.named_steps["classifier"]
        for name, value in PARAMETERS[kind].items():
            self.assertEqual(classifier.get_params()[name], value)

        x = np.arange(120, dtype=float).reshape(60, 2)
        x[0, 0] = np.nan
        y = np.arange(60) >= 30
        model.fit(x, y)
        self.assertFalse(hasattr(fresh.named_steps["imputer"], "statistics_"))
        np.testing.assert_allclose(model.named_steps["imputer"].statistics_, np.nanmedian(x, axis=0))

        probabilities = model.predict_proba(x)
        self.assertEqual(probabilities.shape, (60, 2))
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-7)
        np.testing.assert_allclose(fresh.fit(x, y).predict_proba(x), probabilities)

    def test_logistic_reuses_baseline(self):
        self.assertEqual(str(make_model("logistic")), str(make_pipeline()))
        self.check_pipeline("logistic")

    def test_forest(self):
        self.assertIsInstance(make_model("forest").named_steps["classifier"], RandomForestClassifier)
        self.check_pipeline("forest")

    @unittest.skipUnless(find_spec("xgboost"), "XGBoost is not installed")
    def test_xgboost(self):
        try:
            make_model("xgboost")
        except Exception as error:
            # XGBoost raises its own error during import, before its class is available.
            missing_runtime = "Library not loaded: @rpath/libomp.dylib" in str(error)
            if sys.platform == "darwin" and missing_runtime and not os.getenv("DYLD_FALLBACK_LIBRARY_PATH"):
                self.skipTest(
                    'Missing macOS libomp. Run DYLD_FALLBACK_LIBRARY_PATH='
                    '"$PWD/.venv/lib/python3.12/site-packages/sklearn/.dylibs" '
                    '.venv/bin/python -m unittest tests.test_comparison_models'
                )
            raise
        self.check_pipeline("xgboost")

    def test_metadata_and_invalid_model(self):
        self.assertEqual(json.loads(json.dumps(PARAMETERS, allow_nan=False)), PARAMETERS)
        with self.assertRaisesRegex(ValueError, "Unknown comparison model"):
            make_model("other")
