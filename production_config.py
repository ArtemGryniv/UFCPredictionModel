"""Versioned serving contract. Legacy six-feature artifacts stay separate."""
from model_config import PROJECT_ROOT
from training.adjusted_experiments import EXPANDED

MODEL_VERSION = "phase7-v1"
FEATURE_VERSION = "phase7-a03"
MODEL_DIR = PROJECT_ROOT / "artifacts" / MODEL_VERSION
MODEL_PATH = MODEL_DIR / "pipeline.joblib"
SELECTION = PROJECT_ROOT / "artifacts" / "phase7-selection" / "selection.json"
FEATURES = tuple(EXPANDED)


def feature_unit(name):
    field = name.removeprefix("adjusted_")
    units = {
        "age_years": "years", "age_squared_centered": "years squared",
        "height_inches": "inches", "reach_inches": "inches",
        "days_since_last_fight": "days", "octagon_minutes": "minutes",
        "avg_fight_seconds": "seconds", "elo_rating": "Elo points", "avg_opponent_elo": "Elo points",
        "prior_fights": "fights", "fights_last_365_days": "fights",
        "win_streak": "fights", "loss_streak": "fights",
    }
    if field.endswith("_per_15"):
        return "per 15 minutes"
    if field.endswith("_per_min") or field in ("sig_strike_differential", "last_3_sig_differential"):
        return "per minute"
    return units.get(field, "fraction")
