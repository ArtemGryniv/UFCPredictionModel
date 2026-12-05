import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_config import FEATURE_COLUMNS
from predict import load_model, predict_matchup


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def setUp(self):
        self.features = dict(zip(FEATURE_COLUMNS, [2.0, -1.0, 3.0, 5.0, 0.2, -90.0]))

    def test_matches_pipeline_without_training_and_ignores_mapping_order(self):
        row = pd.DataFrame([self.features], columns=list(FEATURE_COLUMNS))
        expected = self.model.predict_proba(row)[0]
        with patch.object(self.model, "fit", side_effect=AssertionError("Must not train")):
            result = predict_matchup(dict(reversed(list(self.features.items()))), model=self.model)
        np.testing.assert_allclose(
            [result["fighter_b_probability"], result["fighter_a_probability"]],
            expected, rtol=0, atol=1e-12,
        )

    def test_complementary_swap_with_missing_values(self):
        for missing in [[], ["REACH_DIFF"], list(FEATURE_COLUMNS)]:
            features = {key: None if key in missing else value for key, value in self.features.items()}
            reverse = {key: None if value is None else -value for key, value in features.items()}
            forward = predict_matchup(features, model=self.model)
            backward = predict_matchup(reverse, model=self.model)
            self.assertAlmostEqual(forward["fighter_a_probability"], backward["fighter_b_probability"], places=12)
            self.assertAlmostEqual(sum(forward.values()), 1.0, places=12)
            self.assertTrue(all(0 <= value <= 1 for value in forward.values()))

    def test_default_load_matches_reused_model(self):
        self.assertEqual(predict_matchup(self.features), predict_matchup(self.features, model=self.model))

    def test_rejects_invalid_inputs(self):
        for invalid in [None, {}, {**self.features, "extra": 1},
                        {**self.features, "AGE_DIFF": "2"},
                        {**self.features, "AGE_DIFF": True},
                        {**self.features, "AGE_DIFF": float("inf")}]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                predict_matchup(invalid, model=self.model)


if __name__ == "__main__":
    unittest.main()
