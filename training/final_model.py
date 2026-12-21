"""Fit the frozen A03 configuration, then evaluate it on the separate 2026 period."""
from datetime import date
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from production_config import FEATURES, MODEL_DIR, MODEL_VERSION, FEATURE_VERSION, SELECTION, feature_unit
from training.adjusted_experiments import audit
from training.adjusted_history import build_adjusted_history
from training.aggregation import build_fighter_bout_stats
from training.baseline import make_pipeline
from training.data import HOLDOUT_START, dataset_hash
from training.experiment_data import differences, load_development, load_sample
from training.performance import KEYS
from training.smoothing import DEFAULT_STRENGTHS, RateSmoother
from training.walk_forward import score


END = date(2027, 1, 1)


def period(fights):
    return {"start": fights.DATE.min().date().isoformat(), "end": fights.DATE.max().date().isoformat(),
            "distinct_fights": len(fights)}


def matrix(fights, history, bouts, smoother, *, evaluation=False):
    audit(bouts, history)
    adjusted = build_adjusted_history(bouts, history, **({"as_of": END} if evaluation else {}))
    merged = history.merge(adjusted, on=KEYS, how="left", validate="one_to_one")
    if merged.filter(regex="^adjusted_").isna().any().any():
        raise ValueError("Missing adjusted history")
    return differences(fights, smoother.transform(merged), FEATURES)


def mirror(x, fights):
    y = fights.TARGET.to_numpy()
    return pd.concat([x, -x], ignore_index=True), np.r_[y, 1-y]


def fit(connection, selection):
    fights, history = load_development(connection)
    if dataset_hash(fights) != selection["fight_hash"]:
        raise ValueError("Development fights changed after selection")
    if list(FEATURES) != selection["feature_order"]:
        raise ValueError("Unexpected selected inputs")
    if not all(np.isfinite(selection[k]) and selection[k] > 0 for k in ("C", "scale")):
        raise ValueError("Invalid frozen settings")
    bouts = build_fighter_bout_stats(connection, before=HOLDOUT_START)
    strengths = {key: value * 2 for key, value in DEFAULT_STRENGTHS.items()}
    smoother = RateSmoother(**strengths).fit(history, cutoff=HOLDOUT_START)
    x = matrix(fights, history, bouts, smoother)
    train, labels = mirror(x, fights)
    pipeline = make_pipeline().set_params(classifier__C=selection["C"]).fit(train, labels)
    # Positive temperature scaling is linear on the logit. Fold it in exactly once.
    classifier = pipeline["classifier"]
    classifier.coef_ *= selection["scale"]
    classifier.intercept_ *= selection["scale"]
    benchmark = make_pipeline().fit(train[["prior_win_rate"]], labels)
    return pipeline, benchmark, smoother, fights, x


def evaluate(connection, trained, path):
    pipeline, benchmark, smoother, train, original = trained
    fights, history = load_sample(connection, before=END)
    mask = fights.DATE >= pd.Timestamp(HOLDOUT_START)
    test = fights.loc[mask]
    if test.empty or dataset_hash(fights.loc[~mask]) != dataset_hash(train):
        raise ValueError("Empty holdout or development sample mismatch")
    bouts = build_fighter_bout_stats(connection, before=END)
    x = matrix(fights, history, bouts, smoother, evaluation=True)
    pd.testing.assert_frame_equal(x.loc[~mask], original, check_exact=False, atol=1e-10, rtol=1e-10)
    inputs, y = mirror(x.loc[mask], test)
    p = pipeline.predict_proba(inputs)[:, 1]
    reloaded = joblib.load(path)
    np.testing.assert_allclose(p, reloaded.predict_proba(inputs)[:, 1], atol=1e-12, rtol=0)
    forward, reverse = np.split(p, 2)
    np.testing.assert_allclose(forward + reverse, 1, atol=1e-10, rtol=0)
    predictions = test[["URL", "DATE", "TARGET"]].copy()
    predictions["forward"] = forward
    predictions["reverse"] = reverse
    rates = inputs[["prior_win_rate"]]
    heuristic = np.sign(rates.prior_win_rate.fillna(0).to_numpy()) * 0.5 + 0.5
    evaluation = {
        **score(y, p), "evaluation_rows": len(y), "distinct_test_fights": len(test),
        "neutral_baseline": {"accuracy": 0.5},
        "win_rate_heuristic": {"accuracy": float(np.mean(np.where(heuristic == 0.5, 0.5, heuristic == y)))},
        "win_rate_only_logistic_regression": score(y, benchmark.predict_proba(rates)[:, 1]),
    }
    return predictions, evaluation


def main():
    if MODEL_DIR.exists():
        raise FileExistsError("Keep the frozen release. Use a new version for another release.")
    selection_bytes = SELECTION.read_bytes()
    selection = json.loads(selection_bytes)
    with TemporaryDirectory(dir=MODEL_DIR.parent) as staging:
        folder = Path(staging)
        path = folder / "pipeline.joblib"
        with get_engine().connect() as connection, threadpool_limits(limits=1, user_api="blas"):
            connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            trained = fit(connection, selection)
            pipeline, _, smoother, train, _ = trained
            joblib.dump(pipeline, path)
            predictions, evaluation = evaluate(connection, trained, path)
        predictions.to_csv(folder / "predictions.csv", index=False)
        metadata = {
            "model_version": MODEL_VERSION, "feature_version": FEATURE_VERSION,
            "feature_order": FEATURES, "feature_direction": "A minus B",
            "feature_units": [feature_unit(name) for name in FEATURES],
            "target": {"0": "B wins", "1": "A wins"},
            "dependencies": {name: version(name) for name in ("scikit-learn", "numpy", "pandas", "joblib", "scipy")},
            "split": {"cutoff_date": HOLDOUT_START.isoformat(), "train": period(train), "test": period(predictions)},
            "selection": {"C": selection["C"], "scale": selection["scale"],
                          "sha256": hashlib.sha256(selection_bytes).hexdigest()},
            "smoothing_priors": smoother.priors_.iloc[-1].to_dict(),
            "evaluation": evaluation,
            "verification": {"reload_parity": True, "swap_symmetry": True, "development_matrix_parity": True},
            "artifact": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        }
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        folder.rename(MODEL_DIR)
        print(metadata["split"], {k: evaluation[k] for k in ("accuracy", "log_loss", "brier_score", "roc_auc")})


if __name__ == "__main__":
    main()
