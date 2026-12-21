import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from training.ablation import ALL
from training.diagnostics import comparisons
from training.experiments import paired_probabilities
from training.representations import INTERACTIONS, LAYOUTS, matchup_features, orient


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        day = pd.Timestamp("2021-01-01")
        self.fights = pd.DataFrame({"DATE": [day], "a_id": [1], "b_id": [2]}, index=[8])
        self.history = pd.DataFrame(0.0, columns=ALL, index=[0, 1])
        self.history["fighter_id"] = [1, 2]
        self.history["as_of_date"] = day
        self.history["takedowns_per_15"] = [3, 1]
        self.history["smoothed_takedown_defense"] = [0.75, 0.5]
        self.history["sig_strike_accuracy"] = [0.4, 0.5]
        self.history["sig_strike_defense"] = [0.6, 0.4]
        self.history["knockdowns_per_15"] = [2, 1]
        self.history["knockdowns_suffered_per_15"] = [1, 2]
        self.history["submission_attempts_per_15"] = [2, 1]
        self.history["submission_loss_rate"] = [0.1, 0.2]
        self.history["reach_inches"] = [72, 70]
        self.history["sig_strikes_attempted_per_min"] = [5, 3]
        self.history["age_years"] = [32, 30]
        self.history["days_since_last_fight"] = [365.25, 30]

    def test_interactions_and_swap_all_layouts(self):
        frame = matchup_features(self.fights, self.history).assign(TARGET=1)
        reverse = matchup_features(self.fights.assign(a_id=2, b_id=1), self.history)
        np.testing.assert_allclose(frame[list(INTERACTIONS)].to_numpy()[0], [1.25, 0.04, 3, 0.3, 10, 2])
        for fields, width in zip(LAYOUTS.values(), [40, 80, 120, 46], strict=True):
            x, y = orient(frame, fields)
            self.assertEqual(x.shape, (2, width))
            np.testing.assert_array_equal(y, [1, 0])
            np.testing.assert_allclose(x[1], reverse[list(fields)].to_numpy()[0])

    def test_missing_reach_keeps_opponent_measurement(self):
        self.history.loc[0, "reach_inches"] = np.nan
        row = matchup_features(self.fights, self.history).iloc[0]
        self.assertTrue(pd.isna(row.reach_volume))
        self.assertTrue(pd.isna(row.reach_inches))
        self.assertEqual(row.b_reach_inches, 70)

    def test_predictions_are_order_invariant(self):
        model = Mock()
        model.predict_proba.return_value = np.array([[0.3, 0.7], [0.68, 0.32]])
        p = paired_probabilities(model, None, symmetrize=True)
        np.testing.assert_allclose(p, [0.69, 0.31])

    def test_only_pairs_against_reference(self):
        rows = pd.DataFrame({
            "URL": ["a"], "DATE": pd.to_datetime(["2020-01-01"]), "TARGET": [1],
            "R00": [0.4], "R00_reverse": [0.6], "R01": [0.8], "R01_reverse": [0.2],
        })
        result = comparisons(rows, baseline_only=True)
        self.assertEqual(result.reference.tolist(), ["R00"])
        self.assertEqual(result.accuracy.tolist(), [1.0])
