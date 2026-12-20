"""Year-by-year model selection on development fights only."""
import json
import statistics

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from database.connection import get_engine
from features import FEATURE_VERSION
from model_config import FEATURE_COLUMNS, PROJECT_ROOT
from training.baseline import both_orders, make_pipeline
from training.data import HOLDOUT_START, dataset_hash, get_training_data


VALIDATION_YEARS = tuple(range(2019, HOLDOUT_START.year))
METRICS = ("accuracy", "log_loss", "brier_score", "roc_auc")


def yearly_splits(data, years=VALIDATION_YEARS, window=None):
    """Split whole bouts before mirroring. A window counts full calendar years."""
    if data["DATE"].isna().any() or not data["URL"].is_unique:
        raise ValueError("Each fight needs a date and a unique URL before splitting.")
    if window is not None and window < 1:
        raise ValueError("The training window must be positive.")
    if len(set(years)) != len(years):
        raise ValueError("Validation years must be unique.")

    fight_year = data["DATE"].dt.year
    for year in years:
        if year >= HOLDOUT_START.year:
            raise ValueError("Final holdout years cannot be used for validation.")

        training = fight_year < year
        if window is not None:
            training &= fight_year >= year - window

        train = data.loc[training]
        validation = data.loc[fight_year == year]
        if train.empty or validation.empty:
            raise ValueError(f"Missing training or validation fights for {year}")
        yield year, train, validation


def score(targets, probabilities):
    # Fixed probability bands make calibration comparable across windows.
    bands = np.minimum((probabilities * 10).astype(int), 9)
    calibration = []
    for index in range(10):
        mask = bands == index
        if not mask.any():
            continue

        predicted = float(probabilities[mask].mean())
        observed = float(targets[mask].mean())
        calibration.append({
            "lower_bound": index / 10,
            "upper_bound": (index + 1) / 10,
            "evaluation_rows": int(mask.sum()),
            "mean_prediction": predicted,
            "observed_win_rate": observed,
            "calibration_gap": observed - predicted,
        })

    return {
        "accuracy": float(accuracy_score(targets, probabilities >= 0.5)),
        "log_loss": float(log_loss(targets, probabilities)),
        "brier_score": float(brier_score_loss(targets, probabilities)),
        "roc_auc": float(roc_auc_score(targets, probabilities)),
        "calibration": calibration,
    }


def evaluate_window(data, estimator, *, years=VALIDATION_YEARS, window=None):
    folds = []
    targets = []
    predictions = []

    for year, train, validation in yearly_splits(data, years, window):
        # Fit the imputer, scaler and classifier from scratch for every fold.
        model = clone(estimator)
        x_train, y_train = both_orders(train)
        model.fit(x_train, y_train)

        x_valid, y_valid = both_orders(validation)
        probabilities = model.predict_proba(x_valid)[:, 1]
        targets.append(y_valid.to_numpy())
        predictions.append(probabilities)
        folds.append({
            "year": year,
            "training_start": train.DATE.min().date().isoformat(),
            "training_end": train.DATE.max().date().isoformat(),
            "training_fights": len(train),
            "validation_start": validation.DATE.min().date().isoformat(),
            "validation_end": validation.DATE.max().date().isoformat(),
            "validation_fights": len(validation),
            "evaluation_rows": len(y_valid),
            **score(y_valid.to_numpy(), probabilities),
        })

    summary = {}
    for metric in METRICS:
        values = [fold[metric] for fold in folds]
        summary[metric] = {
            "mean": statistics.mean(values),
            "std": statistics.pstdev(values),
        }

    return {
        "window_years": window,
        "folds": folds,
        "annual": summary,
        "distinct_validation_fights": sum(fold["validation_fights"] for fold in folds),
        "pooled": score(np.concatenate(targets), np.concatenate(predictions)),
    }


def compare_windows(data):
    if (data.DATE >= pd.Timestamp(HOLDOUT_START)).any():
        raise ValueError("Remove the final holdout before comparing windows.")

    model = make_pipeline()
    results = {}
    for window in (None, 1, 5, 10):
        label = "expanding" if window is None else f"last_{window}_years"
        results[label] = evaluate_window(data, model, window=window)

    return {
        "model": "logistic_regression",
        "feature_version": FEATURE_VERSION,
        "feature_order": list(FEATURE_COLUMNS),
        "dataset_sha256": dataset_hash(data),
        "development_fights": len(data),
        "holdout_start": HOLDOUT_START.isoformat(),
        "protocol": (
            "Annual refits. Each bout is scored in both orientations. "
            "Annual summaries weight years equally. Pooled scores weight bouts equally."
        ),
        "windows": results,
    }


def main():
    with get_engine().connect() as connection:
        data = get_training_data(connection)
    report = compare_windows(data)
    output = PROJECT_ROOT / "artifacts" / "phase6-postgres-baseline" / "walk_forward.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    for fold in report["windows"]["expanding"]["folds"]:
        print(f"{fold['year']}  train={fold['training_fights']}  validate={fold['validation_fights']}  "
              f"accuracy={fold['accuracy']:.2%}  log loss={fold['log_loss']:.5f}")

    for label, result in report["windows"].items():
        pooled = result["pooled"]
        print(f"{label:16}  accuracy={pooled['accuracy']:.2%}  log loss={pooled['log_loss']:.5f}  "
              f"Brier={pooled['brier_score']:.5f}  AUC={pooled['roc_auc']:.5f}")
    print("Saved", output)


if __name__ == "__main__":
    main()
