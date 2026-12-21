import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from training.final_selection import GRID, SCALE_BOUNDS, YEARS, choose, fit_scale, run, select


def sample():
    rows = []
    for year in YEARS:
        for i in range(8):
            row = {
                "URL": f"{year}/{i}", "DATE": pd.Timestamp(year, 1, 1),
                "TARGET": int(i < 6),
            }
            for c in GRID:
                row[f"C{c:g}"] = 0.6 if c == 0.01 else 0.9
            rows.append(row)
    return pd.DataFrame(rows)


class FinalSelectionTests(unittest.TestCase):
    def test_known_scale_and_symmetry(self):
        inputs = np.full(8, logit(0.6))
        truth = np.array([1] * 6 + [0, 0])
        scale = fit_scale(inputs, truth)
        self.assertAlmostEqual(scale, logit(0.75) / logit(0.6))
        self.assertAlmostEqual(scale, fit_scale(-inputs, 1 - truth))
        np.testing.assert_allclose(expit(scale * inputs) + expit(-scale * inputs), 1)
        self.assertEqual(fit_scale(inputs, np.ones(8)), SCALE_BOUNDS[1])
        self.assertEqual(fit_scale(inputs, np.zeros(8)), SCALE_BOUNDS[0])
        self.assertEqual(fit_scale(np.zeros(8), truth), 1)

    def test_scaling_rule(self):
        selection, predicted, annual, summary = select(sample())
        self.assertEqual(selection["calibration"], "scaled")
        self.assertEqual(selection["C"], 0.01)
        self.assertEqual(len(annual), 14)
        np.testing.assert_allclose(predicted.scaled, 0.75)
        self.assertLess(summary.iloc[1].log_loss, summary.iloc[0].log_loss)
        self.assertEqual(summary.iloc[1].accuracy, summary.iloc[0].accuracy)

    def test_ties_favor_raw_and_smaller_c(self):
        data = sample()
        for c in GRID:
            data[f"C{c:g}"] = 0.5
        selection, _, _, _ = select(data)
        self.assertEqual(selection["C"], min(GRID))
        self.assertEqual(selection["calibration"], "raw")
        self.assertEqual(selection["scale"], 1)

    def test_date_isolation(self):
        data = sample()
        alternate = data.copy()
        alternate.loc[data.DATE.dt.year >= 2022, "TARGET"] ^= 1
        self.assertEqual(choose(data, 2022), choose(alternate, 2022))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            choose(data[data.DATE.dt.year != 2017], 2022)
        with self.assertRaisesRegex(ValueError, "unique development"):
            select(pd.concat([data, data]))
        with self.assertRaisesRegex(ValueError, "unique development"):
            select(data.assign(DATE=pd.Timestamp(2026, 1, 1)))

    def test_holdout_rejected_for_every_input(self):
        for holdout in ("DATE", "as_of_date", "event_date"):
            frames = []
            for field in ("DATE", "as_of_date", "event_date"):
                frames.append(pd.DataFrame({field: [pd.Timestamp(2026 if field == holdout else 2025, 1, 1)]}))
            with self.assertRaisesRegex(ValueError, "development"):
                run(*frames)
