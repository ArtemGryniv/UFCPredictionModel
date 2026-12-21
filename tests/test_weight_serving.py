import math
import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api import API_PREFIX, create_app
from weight_adjustment import adjust_matchup, latest_divisions

if __package__:
    from .test_serving_api import catalog
else:
    from test_serving_api import catalog


class WeightServingTests(unittest.TestCase):
    def test_latest_standard_handles_gaps_and_conflicts(self):
        rows = pd.DataFrame([
            (1, 1, "Lightweight Bout"), (1, 2, "UFC Light Heavyweight Title Bout"),
            (1, 3, "Catch Weight Bout"), (2, 1, "Women's Flyweight Bout"),
            (2, 1, "Women's Flyweight Title Bout"), (3, 1, "Flyweight"),
            (3, 2, "Lightweight"), (3, 2, "Heavyweight"), (4, 3, "Open Weight Bout"),
        ], columns=["fighter_id", "event_date", "weight_class"])
        rows.event_date = pd.to_datetime(rows.event_date, unit="D", origin="2020-01-01")
        expected = {1: ("Light Heavyweight", "2020-01-03"), 2: ("Women's Flyweight", "2020-01-02")}
        self.assertEqual(latest_divisions(rows), expected)
        self.assertEqual(latest_divisions(rows.iloc[::-1]), expected)

    def test_curve_and_skipped_cases(self):
        for gap, label in enumerate(["Flyweight", "Bantamweight", "Featherweight", "Lightweight",
                                     "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight"]):
            p, rule = adjust_matchup(0.5, label, "Flyweight")
            shift = [0, 0, 0.2, 8 / 13, 1, 1.28, 25 / 17, 1.6][gap]
            self.assertAlmostEqual(p, 1 / (1 + math.exp(-shift)))
            self.assertEqual(rule["applied"], gap >= 2)
            self.assertEqual(rule["division_gap"], gap)
            self.assertAlmostEqual(rule["log_odds_shift"], shift)
        for label, reason in [(None, "unknown"), ("Catch Weight", "unknown"),
                              ("Women's Flyweight", "incompatible"), ("Light Heavyweight", "below_threshold")]:
            p, rule = adjust_matchup(0.34, label, "Heavyweight")
            self.assertEqual(p, 0.34)
            self.assertFalse(rule["applied"])
            self.assertEqual(rule["reason"], reason)
            self.assertEqual(rule["log_odds_shift"], 0)
        self.assertTrue(adjust_matchup(0.5, "Women's Featherweight", "Women's Strawweight")[1]["applied"])
        self.assertEqual(adjust_matchup(1, "Heavyweight", "Flyweight")[1]["reason"], "boundary")

    def test_real_pipeline_separates_manual_effect_in_both_orders(self):
        data = catalog()
        for fighter, name in zip(data["fighters"], ["Heavyweight", "Featherweight"]):
            fighter.update(weight_class=name, weight_class_date="2026-04-01")
        with patch("api.load_database_catalog", return_value=data), TestClient(create_app()) as client:
            details = client.get(API_PREFIX + "/fighters/" + "1"*16).json()["fighter"]
            self.assertEqual(details["weight_class"], "Heavyweight")
            self.assertEqual(details["weight_class_date"], "2026-04-01")
            results = []
            for first, second in [("1", "2"), ("2", "1")]:
                response = client.post(API_PREFIX + "/predictions", json={
                    "fighter_a_id": first*16, "fighter_b_id": second*16,
                })
                self.assertEqual(response.status_code, 200)
                result = response.json()
                rule = result["weight_adjustment"]
                shift = 1.28 if first == "1" else -1.28
                self.assertAlmostEqual(rule["log_odds_shift"], shift)
                self.assertTrue(rule["applied"])
                self.assertEqual(len(result["features"]), 48)
                terms = result["explanation"]
                raw = terms["intercept"] + sum(term["log_odds"] for term in terms["contributions"])
                self.assertAlmostEqual(1 / (1 + math.exp(-raw)), result["model_fighter_a_probability"])
                self.assertAlmostEqual(1 / (1 + math.exp(-raw - shift)), result["fighter_a_probability"])
                results.append(result)
            for prefix in ("", "model_"):
                self.assertAlmostEqual(results[0][prefix + "fighter_a_probability"],
                                       results[1][prefix + "fighter_b_probability"])
