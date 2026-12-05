"""Load the saved pipeline and predict from precomputed A-minus-B features."""

from collections.abc import Mapping
from numbers import Real

import joblib
import numpy as np
import pandas as pd

from model_config import FEATURE_COLUMNS, MODEL_PATH


def load_model(path=MODEL_PATH):
    """Load a trusted local artifact; this does not train or fit anything."""
    model = joblib.load(path)
    if list(model.feature_names_in_) != list(FEATURE_COLUMNS):
        raise ValueError("Saved model feature order does not match this application.")
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected classes 0 (B wins) and 1 (A wins).")
    return model


def predict_matchup(features: Mapping[str, float | None], *, model=None):
    """Return A/B win probabilities for exactly six named differences.

    All differences are A minus B, in years, inches, fights, win-rate
    fraction (0–1), and days. None/NaN uses the saved median imputer.
    Pass a model from load_model() to reuse it across multiple requests.
    """
    if not isinstance(features, Mapping):
        raise ValueError("Features must be a mapping of feature names to numbers.")
    missing = set(FEATURE_COLUMNS) - features.keys()
    extra = features.keys() - set(FEATURE_COLUMNS)
    if missing or extra:
        raise ValueError(f"Invalid feature names: missing={sorted(missing)}, extra={sorted(extra)}")
    values = []
    for name in FEATURE_COLUMNS:
        value = features[name]
        if value is None:
            value = np.nan
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number or None.")
        if np.isinf(value):
            raise ValueError(f"{name} must not be infinite.")
        values.append(float(value))
    if model is None:
        model = load_model()
    row = pd.DataFrame([values], columns=list(FEATURE_COLUMNS))
    probabilities = model.predict_proba(row)[0]
    return {
        "fighter_a_probability": float(probabilities[1]),
        "fighter_b_probability": float(probabilities[0]),
    }
