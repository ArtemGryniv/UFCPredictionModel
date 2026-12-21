"""Phase 6.7 paired experiments with the original T01 annual settings."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.ablation import ALL
from training.adjusted_history import GRAPPLING, SPECS, STRIKING, build_adjusted_history
from training.aggregation import build_fighter_bout_stats
from training.comparison_models import make_model
from training.data import HOLDOUT_START, dataset_hash
from training.diagnostics import check_predictions
from training.experiment_data import differences, load_development
from training.experiments import evaluate, metrics, smoothed_folds
from training.model_comparison import save
from training.performance import KEYS, TOTALS, build_performance_history
from training.tuning import OUTPUT as REFERENCE


OUTPUT = REFERENCE.parent / "phase6-adjusted"
NEW_STRIKING = tuple("adjusted_" + name for name in STRIKING)
NEW_GRAPPLING = tuple("adjusted_" + name for name in GRAPPLING)
EXPANDED = ALL + NEW_STRIKING + NEW_GRAPPLING
REPLACED = tuple("adjusted_" + name if name in SPECS else name for name in ALL)
TRIALS = {
    "T01": ("Tuned logistic", ALL),
    "A01": ("Add adjusted striking", ALL + NEW_STRIKING),
    "A02": ("Add adjusted grappling", ALL + NEW_GRAPPLING),
    "A03": ("Add all eight", EXPANDED),
    "A04": ("Replace eight raw rates", REPLACED),
}


def audit(bouts, history):
    rebuilt = build_performance_history(bouts)
    columns = KEYS + TOTALS
    pd.testing.assert_frame_equal(rebuilt[columns], history[columns], check_dtype=False)
    return {
        "fighter_days": len(history), "bouts": bouts.bout_id.nunique(),
        "without_stats": bouts.loc[bouts.stats_seconds == 0, "bout_id"].nunique(),
        "without_control": bouts.loc[bouts.control_measured_seconds == 0, "bout_id"].nunique(),
    }


def expanded_differences(fights, snapshots, fields):
    if tuple(fields) != ALL:
        raise ValueError("Expected the original 40 fields.")
    return differences(fights, snapshots, EXPANDED)


def evaluate_trial(folds, fields, regularization):
    parts = []
    yearly = []
    for year, train, valid in folds:
        model = make_model("logistic").set_params(classifier__C=regularization[year])
        result = evaluate([(year, train, valid)], fields, estimator=lambda: model, out_of_fold=parts)
        yearly.append({**result["yearly"][0], "C": regularization[year]})

    paired = pd.concat(parts, verify_integrity=True)
    labels = pd.concat([valid.set_index("URL").TARGET for _, _, valid in folds])
    pd.testing.assert_index_equal(paired.index, labels.index)
    y = labels.to_numpy()
    scores = metrics(np.r_[y, 1 - y], np.r_[paired.forward, paired.reverse])
    return {"fields": fields, "yearly": yearly, **scores}, paired


def run(fights, history, bouts):
    reference = json.loads((REFERENCE / "results.json").read_text())
    if dataset_hash(fights) != reference["fight_hash"]:
        raise ValueError("Phase 6.5 and 6.7 require the same development bouts.")
    original = pd.read_csv(REFERENCE / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    check_predictions(original, reference)
    baseline = next(t for t in reference["experiments"] if t["id"] == "T01")
    grid = reference["grid_overrides"]["logistic"]
    default = reference["base_parameters"]["logistic"]["C"]
    regularization = {row["year"]: grid[row["option"]].get("C", default) for row in baseline["yearly"]}

    coverage = audit(bouts, history)
    adjusted = build_adjusted_history(bouts, history)
    combined = history.merge(adjusted, on=KEYS, validate="one_to_one", how="left")
    if combined[list(NEW_STRIKING + NEW_GRAPPLING)].isna().any().any():
        raise ValueError("Missing opponent-adjusted feature.")
    folds = smoothed_folds(fights, combined, 2, build_features=expanded_differences)
    predictions = original[["URL", "DATE", "TARGET"]].copy()
    trials = []
    for key, (name, fields) in TRIALS.items():
        result, paired = evaluate_trial(folds, fields, regularization)
        trials.append({"id": key, "name": name, **result})
        np.testing.assert_array_equal(paired.index, predictions.URL)
        predictions[key] = paired.forward.to_numpy()
        predictions[key + "_reverse"] = paired.reverse.to_numpy()
        if key == "T01":
            for column in ["T01", "T01_reverse"]:
                np.testing.assert_allclose(predictions[column], original[column], rtol=0, atol=1e-10)
        print(key, name, result["accuracy"], result["log_loss"], flush=True)

    report = {
        "reference": "T01", "experiments": trials, "audit": coverage,
        "development_fights": len(fights), "validation_fights": len(predictions),
        "fight_hash": reference["fight_hash"], "holdout_start": HOLDOUT_START.isoformat(),
        "smoothing_multiplier": 2, "smoothing_defaults": reference["smoothing_defaults"],
        "specifications": SPECS,
    }
    check_predictions(predictions, report)
    return report, predictions


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
        bouts = build_fighter_bout_stats(conn, before=HOLDOUT_START)
    with threadpool_limits(limits=1, user_api="blas"):
        report, predictions = run(fights, history, bouts)
        save(report, predictions, output=OUTPUT)


if __name__ == "__main__":
    main()
