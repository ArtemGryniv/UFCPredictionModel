import unittest

import pandas as pd

from training.ablation import ALL
from training.experiments import evaluate, selection_path


class ExperimentTests(unittest.TestCase):
    def test_selection_uses_only_completed_folds_and_weights_by_bout(self):
        full = {"yearly": [
            {"year": 2019, "log_loss": 0.6, "validation_fights": 5},
            {"year": 2020, "log_loss": 0.6, "validation_fights": 20},
        ]}
        removed = {}
        for field in ALL:
            first = field == ALL[0]
            removed[field] = {"yearly": [
                {"log_loss": 0.7 if first else 0.5},
                {"log_loss": 0.55 if first else 0.65},
            ]}
        path, deltas = selection_path(full, removed)
        self.assertEqual(path[2019], ALL)
        self.assertEqual(path[2020], ALL[:1])
        self.assertAlmostEqual(deltas[ALL[0]], -0.02)
        self.assertAlmostEqual(deltas[ALL[1]], 0.02)

    def test_folds_have_unmirrored_counts_and_local_feature_sets(self):
        frame = pd.DataFrame({"TARGET": [0, 1, 0, 1], "x": [-1, 2, -2, 1], "y": [2, 0, 1, 0]})
        folds = [(2019, frame, frame), (2020, frame, frame)]
        result = evaluate(folds, {2019: ("x", "y"), 2020: ("x",)})
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual([f["dimensions"] for f in result["yearly"]], [2, 1])
        self.assertEqual(result["yearly"][0]["validation_fights"], 4)
