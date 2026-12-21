"""Serve the frozen A03 pipeline using the published fighter catalog."""
import math

from scipy.special import expit

from explanations import explain
from weight_adjustment import adjust_matchup
from fighters import FighterPredictor
from production_config import FEATURES, FEATURE_VERSION, MODEL_VERSION


def matchup_differences(first, second):
    values = {}
    for field in FEATURES:
        a = first["model_stats"][field]
        b = second["model_stats"][field]
        values[field] = None if a is None or b is None else a - b
    return values


class ExpandedPredictor(FighterPredictor):
    """Share search and identity resolution with the offline predictor."""

    def __init__(self, catalog, model, priors):
        if catalog["schema_version"] != 2 or catalog["feature_version"] != FEATURE_VERSION:
            raise ValueError("Unsupported expanded fighter snapshot version.")
        if tuple(model.feature_names_in_) != FEATURES or list(model.classes_) != [0, 1]:
            raise ValueError("Unexpected expanded model inputs or classes.")
        self.catalog = catalog
        self.model = model
        self.priors = priors
        self.fighters = {fighter["id"]: fighter for fighter in catalog["fighters"]}
        for fighter in self.fighters.values():
            for group in ("model_stats", "performance"):
                values = fighter[group]
                if set(values) != set(FEATURES) or any(v is not None and not math.isfinite(v) for v in values.values()):
                    raise ValueError("Incomplete or invalid serving statistics.")

    def predict(self, fighter_a, fighter_b):
        a, b = self.resolve(fighter_a), self.resolve(fighter_b)
        if a["id"] == b["id"] or not all(f["prediction_eligible"] for f in (a, b)):
            raise ValueError("Choose two distinct fighters with decisive fight history.")
        features = matchup_differences(a, b)
        explanation = explain(self.model, features)
        # The calibrated logistic classifier is additive on the log-odds scale.
        terms = explanation["contributions"]
        logit = explanation["intercept"] + math.fsum(item["log_odds"] for item in terms)
        calibrated = float(expit(logit))
        probability, adjustment = adjust_matchup(calibrated, a.get("weight_class"), b.get("weight_class"))
        return {
            "fighter_a": a, "fighter_b": b,
            "fighter_a_probability": probability, "fighter_b_probability": 1 - probability,
            "model_fighter_a_probability": calibrated,
            "model_fighter_b_probability": 1 - calibrated,
            "weight_adjustment": adjustment,
            "features": features, "explanation": explanation,
            "model_version": MODEL_VERSION, "feature_version": FEATURE_VERSION,
            "feature_as_of": self.catalog["feature_as_of"], "data_through": self.catalog["data_through"],
            "estimate_type": "Historical snapshot estimate for a hypothetical matchup",
        }
