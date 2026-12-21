import unittest

from database.models import FeatureSnapshot
from model_config import FEATURE_COLUMNS
from training.ablation import ALL, BASE, GROUPS, ablations, select_features


class AblationTests(unittest.TestCase):
    def test_schema_and_baseline_order(self):
        self.assertEqual(len(ALL), 40)
        self.assertEqual(len(set(ALL)), 40)
        self.assertTrue(set(ALL).issubset(FeatureSnapshot.__table__.columns.keys()))
        names = {"age_years": "age", "height_inches": "height", "reach_inches": "reach"}
        columns = tuple(names.get(field, field).upper() + "_DIFF" for field in BASE)
        self.assertEqual(columns, FEATURE_COLUMNS)

    def test_group_and_field_removals_preserve_order(self):
        runs = list(ablations())
        variants = dict(runs)
        self.assertEqual(len(runs), 53)
        self.assertEqual(len(variants), 53)
        self.assertEqual(len(set(variants.values())), 53)
        self.assertNotIn(BASE, variants.values())
        self.assertNotIn(ALL, variants.values())

        for name, group in GROUPS.items():
            if group != BASE:
                self.assertEqual(variants[f"Baseline + {name}"], BASE + group)
            self.assertEqual(set(ALL) - set(variants[f"All - {name}"]), set(group))

        for field in ALL:
            remaining = list(ALL)
            remaining.remove(field)
            self.assertEqual(variants[f"All - {field}"], tuple(remaining))

    def test_selection_uses_positive_deltas_in_schema_order(self):
        deltas = dict.fromkeys(reversed(ALL), 0)
        self.assertEqual(select_features(deltas), BASE)
        deltas["elo_rating"] = 0.01
        deltas["prior_fights"] = -0.02
        deltas["age_years"] = 0.001
        self.assertEqual(select_features(deltas), ("age_years", "elo_rating"))

    def test_selection_rejects_incomplete_or_invalid_results(self):
        with self.assertRaises(ValueError):
            select_features({"elo_rating": 0.01})
        for invalid in (float("nan"), float("inf")):
            deltas = dict.fromkeys(ALL, 0)
            deltas["elo_rating"] = invalid
            with self.assertRaises(ValueError):
                select_features(deltas)
