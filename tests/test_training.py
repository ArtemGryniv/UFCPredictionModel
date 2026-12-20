import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from model_config import FEATURE_COLUMNS, PROJECT_ROOT
from predict import load_model
from training.baseline import fit_baseline
from training.data import get_training_data


class TrainingTests(unittest.TestCase):
    def test_missing_snapshot_is_an_error(self):
        bad = pd.DataFrame({
            "URL": ["fight"], "DATE": [pd.Timestamp("2020-01-01")], "THROUGH_A": [pd.NaT],
        })
        with patch("training.data.pd.read_sql", return_value=bad):
            with self.assertRaisesRegex(ValueError, "Missing or invalid"):
                get_training_data(None)


def verify_baseline(connection):
    data = get_training_data(connection)
    expected = pd.read_csv(PROJECT_ROOT / "data/processed/phase1_model_data.csv", parse_dates=["DATE"])
    expected = expected.loc[expected.DATE < "2026-01-01", data.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(data, expected, check_dtype=False, atol=1e-12, rtol=0)

    train = data[data.DATE < "2023-04-22"]
    features = data[list(FEATURE_COLUMNS)]
    refit = fit_baseline(train).predict_proba(features)
    original = load_model().predict_proba(features)
    np.testing.assert_allclose(refit, original, atol=1e-12, rtol=0)
    return len(train), len(data), np.abs(refit - original).max()
