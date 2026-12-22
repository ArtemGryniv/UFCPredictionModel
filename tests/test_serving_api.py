"""Production contract and numerical equivalence across the API boundary."""
from copy import deepcopy
import json
import math
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd

from api import API_PREFIX, create_app, refreshed_predictor
from production_config import FEATURES, FEATURE_VERSION, MODEL_DIR, MODEL_VERSION


def catalog():
    fighters = []
    for number in (1, 2):
        values = dict.fromkeys(FEATURES, 0.0)
        values.update(age_years=26 + number, sig_strike_accuracy=number / 3, reach_inches=None)
        fighters.append({
            "id": str(number) * 16, "name": str(number), "label": str(number),
            "aliases": [], "profile_url": "profile", "last_fight_date": "2026-04-01",
            "prediction_eligible": True, "data_quality_flags": ["missing_reach_inches"],
            "stats": dict(age_years=26 + number, height_inches=70, reach_inches=None,
                          prior_fights=2, prior_wins=1, prior_losses=1, prior_win_rate=0.5,
                          days_since_last_fight=1),
            "performance": dict(values), "model_stats": values,
        })
    return {
        "schema_version": 2, "feature_version": FEATURE_VERSION, "revision": 1,
        "data_through": "2026-04-01", "feature_as_of": "2026-04-02", "fighters": fighters,
    }


class ServingAPITests(unittest.TestCase):
    def test_invalid_body_returns_safe_validation_errors(self):
        with patch("api.load_database_catalog", return_value=catalog()), TestClient(create_app()) as client:
            for body in ['{"private-field": "private-value"}', '{"private-field":']:
                response = client.post(API_PREFIX + "/predictions", content=body,
                                       headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["detail"]["code"], "validation_error")
                self.assertNotIn("private", response.text)

    def test_frozen_pipeline_predictions_and_explanations(self):
        data = catalog()
        app = create_app()
        with patch("api.load_database_catalog", return_value=data) as load, TestClient(app) as client:
            health = client.get(API_PREFIX + "/health").json()
            self.assertEqual(health["model_version"], MODEL_VERSION)
            info = client.get(API_PREFIX + "/models/current").json()
            self.assertEqual(info["feature_order"], list(FEATURES))
            self.assertEqual(info["split"]["cutoff_date"], "2026-01-01")
            details = client.get(API_PREFIX + "/fighters/" + "1"*16).json()["fighter"]
            self.assertIn("performance", details)
            self.assertNotIn("model_stats", details)
            results = []
            for first, second in [("1", "2"), ("2", "1")]:
                response = client.post(API_PREFIX + "/predictions", json={
                    "fighter_a_id": first*16, "fighter_b_id": second*16,
                })
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(len(result["features"]), 48)
                inputs = pd.DataFrame([result["features"]], columns=list(FEATURES), dtype=float)
                p = app.state.predictor.model.predict_proba(inputs)[0, 1]
                self.assertAlmostEqual(p, result["fighter_a_probability"], places=12)
                explanation = result["explanation"]
                terms = explanation["contributions"]
                self.assertEqual(len(terms), 48)
                self.assertTrue(next(t for t in terms if t["feature"] == "reach_inches")["imputed"])
                total = explanation["intercept"] + sum(t["log_odds"] for t in terms)
                self.assertAlmostEqual(math.log(p / (1 - p)), total)
                results.append(result)
            self.assertAlmostEqual(results[0]["fighter_a_probability"], results[1]["fighter_b_probability"])
            load.assert_called_once()
            self.assertEqual(load.call_args.kwargs["priors"],
                             json.loads((MODEL_DIR / "metadata.json").read_text())["smoothing_priors"])

    def test_refresh_reuses_frozen_model_and_rejects_partial_data(self):
        data = catalog()
        app = create_app()
        with patch("api.load_database_catalog", return_value=data) as load, TestClient(app):
            first = app.state.predictor
            load.return_value = None
            self.assertIs(refreshed_predictor(first), first)
            new = deepcopy(data)
            new["revision"] = 2
            load.return_value = new
            second = refreshed_predictor(first)
            self.assertIs(second.model, first.model)
            self.assertIs(second.priors, first.priors)
            self.assertEqual(second.catalog["revision"], 2)
            del new["fighters"][0]["model_stats"]["elo_rating"]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                refreshed_predictor(first)
            self.assertIs(app.state.predictor, first)
