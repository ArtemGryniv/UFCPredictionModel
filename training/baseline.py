"""Shared preprocessing and logistic regression baseline."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_config import FEATURE_COLUMNS


def both_orders(data):
    features = data[list(FEATURE_COLUMNS)]
    targets = data["TARGET"]
    return (
        pd.concat([features, -features], ignore_index=True),
        pd.concat([targets, 1 - targets], ignore_index=True),
    )


def make_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])


def fit_baseline(data):
    features, targets = both_orders(data)
    return make_pipeline().fit(features, targets)
