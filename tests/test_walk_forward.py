import unittest

import numpy as np
import pandas as pd

from model_config import FEATURE_COLUMNS
from training.baseline import make_pipeline
from training.walk_forward import compare_windows, evaluate_window, yearly_splits


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for year in range(2017, 2027):
            for index in range(3):
                rows.append({
                    "URL": f"{year}/{index}",
                    "DATE": pd.Timestamp(year, 2, 1),
                    "TARGET": index % 2,
                    **dict.fromkeys(FEATURE_COLUMNS, float(index + year - 2017)),
                })
        self.data = pd.DataFrame(rows)

    def test_calendar_boundaries_and_identical_validation_sets(self):
        expanding = list(yearly_splits(self.data))
        rolling = list(yearly_splits(self.data, window=1))
        self.assertEqual(len(expanding), 7)
        seen = set()
        for (year, train, validation), (_, recent, same) in zip(expanding, rolling):
            self.assertLess(train.DATE.max(), validation.DATE.min())
            self.assertEqual(set(recent.DATE.dt.year), {year - 1})
            self.assertEqual(len(train), 3 * (year - 2017))
            self.assertEqual(len(validation), 3)
            self.assertFalse(seen.intersection(validation.URL))
            seen.update(validation.URL)
            pd.testing.assert_frame_equal(validation, same)

    def test_fold_isolation(self):
        model = make_pipeline()
        first = evaluate_window(self.data, model)
        self.data.loc[self.data.DATE.dt.year >= 2020, list(FEATURE_COLUMNS)] = 1e6
        second = evaluate_window(self.data, model)
        self.assertEqual(first["folds"][0], second["folds"][0])
        self.assertFalse(hasattr(model.named_steps["scaler"], "mean_"))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            compare_windows(self.data)
        with self.assertRaises(ValueError):
            list(yearly_splits(self.data, years=[2026]))
        with self.assertRaises(ValueError):
            list(yearly_splits(pd.concat([self.data, self.data])))

    def test_metrics_count_distinct_bouts(self):
        data = self.data[self.data.DATE.dt.year < 2026].copy()
        data.loc[0, "HEIGHT_DIFF"] = np.nan
        report = compare_windows(data)
        self.assertEqual(len(report["windows"]), 4)
        for result in report["windows"].values():
            self.assertEqual(result["distinct_validation_fights"], 21)
            calibration = result["pooled"]["calibration"]
            self.assertEqual(sum(row["evaluation_rows"] for row in calibration), 42)
            self.assertAlmostEqual(result["annual"]["accuracy"]["mean"], result["pooled"]["accuracy"])
