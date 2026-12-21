"""Tune each Phase 6.4 configuration using strictly earlier walk-forward results."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.comparison_models import PARAMETERS, make_model
from training.data import HOLDOUT_START, dataset_hash
from training.diagnostics import check_predictions
from training.experiment_data import load_development
from training.experiments import evaluate, metrics, smoothed_folds
from training.model_comparison import OUTPUT as REFERENCE, configurations, save
from training.representations import matchup_features, orient
from training.walk_forward import VALIDATION_YEARS


OUTPUT = REFERENCE.parent / "phase6-tuning"
YEARS = tuple(range(2016, HOLDOUT_START.year))
# First entry always reproduces the fixed Phase 6.4 settings.
GRID = {
    "logistic": [{}, *[{"C": c} for c in (0.001, 0.003, 0.01, 0.03, 0.1)]],
    "forest": [
        {},
        {"max_depth": 4, "min_samples_leaf": 40},
        {"max_depth": 6, "min_samples_leaf": 25, "max_features": 0.3},
        {"max_depth": 7, "min_samples_leaf": 50, "max_features": 0.5},
    ],
    "xgboost": [
        {},
        {"max_depth": 1, "n_estimators": 400},
        {"max_depth": 2, "min_child_weight": 20, "reg_lambda": 5},
        {"max_depth": 2, "n_estimators": 250, "learning_rate": 0.03,
         "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 10},
        {"max_depth": 3, "min_child_weight": 30, "reg_lambda": 15,
         "subsample": 0.8, "colsample_bytree": 0.7, "learning_rate": 0.03},
    ],
}


def fit_candidate(folds, kind, fields, changes):
    def factory():
        pipeline = make_model(kind)
        pipeline["classifier"].set_params(**changes)
        return pipeline

    parts = []
    result = evaluate(
        folds, fields, orient=orient, symmetrize=kind != "logistic",
        estimator=factory, out_of_fold=parts,
    )
    return result["yearly"], pd.concat(parts, verify_integrity=True)


def select(candidates, year):
    """Minimize pooled earlier log loss, breaking exact ties in grid order."""
    scores = []
    for yearly, _ in candidates:
        prior = [fold for fold in yearly if fold["year"] < year]
        if not prior or [fold["year"] for fold in prior] != list(range(YEARS[0], year)):
            raise ValueError("Incomplete tuning history.")
        count = sum(fold["validation_fights"] for fold in prior)
        scores.append(sum(fold["log_loss"] * fold["validation_fights"] for fold in prior) / count)
    best = int(np.argmin(scores))
    return best, scores[best]


def tune(fights, history):
    if (fights.DATE >= pd.Timestamp(HOLDOUT_START)).any() or (history.as_of_date >= pd.Timestamp(HOLDOUT_START)).any():
        raise ValueError("Holdout data cannot enter tuning.")
    fixed = json.loads((REFERENCE / "results.json").read_text())
    if dataset_hash(fights) != fixed["fight_hash"]:
        raise ValueError("Development sample changed. Regenerate Phase 6.4 first.")
    original = pd.read_csv(REFERENCE / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    check_predictions(original, fixed)
    folds = smoothed_folds(fights, history, 2, years=YEARS, build_features=matchup_features)
    rows = pd.concat([valid for year, _, valid in folds if year in VALIDATION_YEARS])
    pd.testing.assert_frame_equal(rows[["URL", "DATE", "TARGET"]].reset_index(drop=True),
                                  original.iloc[:, :3], check_dtype=False)
    predictions = original.iloc[:, :5].copy()
    trials = [fixed["experiments"][0]]
    search = []
    choices = []

    for index, (kind, layout, fields) in enumerate(configurations(), start=1):
        key = f"T{index:02}"
        baseline = fixed["experiments"][index - 1]
        grid = GRID[kind]
        fit = partial(fit_candidate, folds, kind, fields)
        with ThreadPoolExecutor(max_workers=3) as pool:
            candidates = list(pool.map(fit, grid))

        for side, suffix in [("forward", ""), ("reverse", "_reverse")]:
            actual = candidates[0][1].loc[original.URL, side]
            np.testing.assert_allclose(actual, original[baseline["id"] + suffix], atol=1e-9, rtol=0)
        for option, (yearly, _) in enumerate(candidates):
            for fold in yearly:
                search.append({"id": key, "option": option, **fold})

        selected = []
        parts = []
        for year in (*VALIDATION_YEARS, HOLDOUT_START.year):
            option, loss = select(candidates, year)
            choices.append({"id": key, "year": year, "option": option, "prior_log_loss": loss})
            if year == HOLDOUT_START.year:
                continue  # Record a proposed setting only. Never score the holdout.
            yearly, paired = candidates[option]
            fold = yearly[YEARS.index(year)]
            selected.append({**fold, "option": option})
            urls = original.loc[original.DATE.dt.year == year, "URL"]
            parts.append(paired.loc[urls])

        pairs = pd.concat(parts, verify_integrity=True).loc[original.URL]
        predictions[key] = pairs.forward.to_numpy()
        predictions[key + "_reverse"] = pairs.reverse.to_numpy()
        y = original.TARGET.to_numpy()
        pooled = metrics(np.r_[y, 1 - y], np.r_[pairs.forward, pairs.reverse])
        trials.append({
            "id": key, "name": baseline["name"], "model": kind, "layout": layout,
            "fields": fields, "yearly": selected, "fixed_id": baseline["id"],
            "proposed_parameters": {**PARAMETERS[kind], **grid[option]}, **pooled,
        })
        print(key, baseline["name"], pooled, flush=True)

    report = {
        **fixed, "reference": "M01", "experiments": trials, "grid_overrides": GRID,
        "base_parameters": PARAMETERS, "selection": "prior pooled log loss from 2016 onward",
    }
    check_predictions(predictions, report)
    save(report, predictions, output=OUTPUT)
    pd.DataFrame(search).to_csv(OUTPUT / "search.csv", index=False)
    pd.DataFrame(choices).to_csv(OUTPUT / "choices.csv", index=False)


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
    with threadpool_limits(limits=1, user_api="blas"):
        tune(fights, history)


if __name__ == "__main__":
    main()
