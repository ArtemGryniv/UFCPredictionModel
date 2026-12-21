import unittest

import pandas as pd

from training.weight import prior_gaps, transitions
from weight_adjustment import adjust_probability, division_gap


class WeightTests(unittest.TestCase):
    def test_division_labels(self):
        self.assertEqual(division_gap("UFC Interim Light Heavyweight Title Bout", "Heavyweight"), -1)
        self.assertEqual(division_gap("Ultimate Fighter 3 Light Heavyweight Tournament Title Bout",
                                      "Welterweight Bout"), 2)
        self.assertEqual(division_gap("Road to UFC 3 Women's Strawweight Tournament TitleBout",
                                      "Women's Bantamweight"), -2)
        self.assertEqual(division_gap("Heavyweight", "Featherweight"), 5)
        for label in [None, "Super Heavyweight Bout", "Open Weight Bout", "Catch Weight Bout",
                      "Unknown", "Women's Flyweight", "UFC BMF Title Bout"]:
            self.assertIsNone(division_gap(label, "Lightweight"))
            self.assertEqual(adjust_probability(0.4, label, "Lightweight", strength=1), 0.4)

    def test_threshold_default_and_symmetry(self):
        self.assertEqual(adjust_probability(0.3, "Heavyweight", "Flyweight"), 0.3)
        for threshold in (2, 3):
            previous = 0.3
            for gap, first in enumerate(["Flyweight", "Bantamweight", "Featherweight", "Lightweight",
                                         "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight"]):
                a = adjust_probability(0.3, first, "Flyweight", strength=0.2, threshold=threshold)
                b = adjust_probability(0.7, "Flyweight", first, strength=0.2, threshold=threshold)
                self.assertAlmostEqual(a + b, 1)
                self.assertTrue(0 < a < 1)
                if gap < threshold:
                    self.assertEqual(a, 0.3)
                else:
                    self.assertGreater(a, previous)
                previous = a

    def test_boundaries(self):
        for p in (0, 1):
            self.assertEqual(adjust_probability(p, "Flyweight", "Heavyweight", strength=1), p)
        for p, strength, threshold in [(1.1, 0, 2), (0.2, -1, 3), (0.5, float("nan"), 2), (0.5, 0, 1)]:
            with self.assertRaises(ValueError):
                adjust_probability(p, "Flyweight", "Heavyweight", strength=strength, threshold=threshold)

    def test_no_bridging_unknown_or_same_day_and_one_gap_per_bout(self):
        rows = pd.DataFrame([
            (1, 1, 1, "Heavyweight", "LOSS"),
            (2, 1, 2, "Catch Weight Bout", "WIN"),
            (3, 1, 3, "Lightweight", "WIN"),
            (4, 1, 3, "Heavyweight", "WIN"),
            (5, 1, 4, "Welterweight", "WIN"),
            (6, 2, 4, "Heavyweight", "WIN"),
            (7, 1, 5, "Middleweight", "WIN"),
            (7, 2, 5, "Middleweight", "LOSS"),
        ], columns=["bout_id", "fighter_id", "event_date", "weight_class", "result"])
        moves = transitions(rows.iloc[::-1])
        self.assertEqual(moves["change"].tolist(), [1, -2])
        self.assertEqual(prior_gaps(moves)["gap"].tolist(), [-3])
