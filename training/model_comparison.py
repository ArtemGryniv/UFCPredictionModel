"""Phase 6.4 fixed model comparison. Run scripts/python-training -m training.model_comparison."""
from functools import partial
from importlib.metadata import version
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from database.models import EXPANDED_VERSION
from model_config import PROJECT_ROOT
from training.ablation import ALL
from training.comparison_models import PARAMETERS, make_model
from training.data import HOLDOUT_START, dataset_hash
from training.diagnostics import check_predictions, comparisons, generalization
from training.experiment_data import load_development
from training.experiments import evaluate, smoothed_folds
from training.representations import INDIVIDUAL, matchup_features, orient, verify_reference
from training.smoothing import DEFAULT_STRENGTHS
from training.walk_forward import METRICS


OUTPUT = PROJECT_ROOT / "artifacts" / "phase6-comparison"
MODELS = {"logistic": "Logistic regression", "forest": "Random forest", "xgboost": "XGBoost"}
LAYOUTS = {
    "Differences": ALL,
    "Individual": INDIVIDUAL,
    "Combined": INDIVIDUAL + ALL,
}


def configurations():
    for kind in MODELS:
        for layout, fields in LAYOUTS.items():
            if kind == "logistic" and fields != ALL:
                continue
            yield kind, layout, fields


def run(fights, history):
    if (fights.DATE >= pd.Timestamp(HOLDOUT_START)).any():
        raise ValueError("Holdout fights cannot enter the comparison.")
    folds = smoothed_folds(fights, history, 2, build_features=matchup_features)
    validation = pd.concat([valid[["URL", "DATE", "TARGET"]] for _, _, valid in folds])
    predictions = validation.set_index("URL")
    trials = []
    for index, (kind, layout, fields) in enumerate(configurations(), start=1):
        key = f"M{index:02}"
        name = f"{MODELS[kind]} / {layout}"
        parts = []
        # Keep the original logistic scoring unchanged for exact E068 parity.
        symmetrize = kind != "logistic"
        result = evaluate(
            folds, fields, orient=orient, symmetrize=symmetrize,
            estimator=partial(make_model, kind), out_of_fold=parts,
        )
        result.update(
            id=key, name=name, model=kind, layout=layout, parameters=PARAMETERS[kind],
            symmetrize=symmetrize, smoothing=2,
        )
        paired = pd.concat(parts, verify_integrity=True)
        predictions[key] = paired["forward"]
        predictions[key + "_reverse"] = paired["reverse"]
        if kind == "logistic":
            reference = predictions.reset_index().rename(columns={"M01": "R00", "M01_reverse": "R00_reverse"})
            verify_reference(reference)
        trials.append(result)
        print(f"{key} {name}  accuracy {result['accuracy']:.2%}  log loss {result['log_loss']:.5f}", flush=True)

    report = {
        "reference": "E068", "feature_version": EXPANDED_VERSION,
        "development_fights": len(fights), "validation_fights": len(validation),
        "holdout_start": HOLDOUT_START.isoformat(), "fight_hash": dataset_hash(fights),
        "smoothing_defaults": DEFAULT_STRENGTHS,
        "versions": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scikit-learn", "xgboost")},
        "experiments": trials,
    }
    predictions = predictions.reset_index()
    check_predictions(predictions, report)
    return report, predictions


def save(report, predictions, output=OUTPUT):
    paired = comparisons(predictions, baseline_only=True)
    trials = report["experiments"]
    summary = generalization(report)
    summary["inputs"] = [len(t["fields"]) for t in trials]
    for metric in METRICS:
        summary[metric] = [trial[metric] for trial in trials]
    for metric in ("accuracy", "log_loss", "brier_score"):
        delta = summary[metric].iloc[1:].to_numpy() - summary[metric].iloc[0]
        np.testing.assert_allclose(paired[metric], delta, atol=1e-12)

    yearly = []
    for trial in trials:
        for fold in trial["yearly"]:
            yearly.append({"id": trial["id"], "name": trial["name"], **fold})
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for filename, table in [("predictions", predictions), ("summary", summary),
                            ("yearly_metrics", pd.DataFrame(yearly)), ("comparisons", paired)]:
        table.to_csv(output / f"{filename}.csv", index=False)


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
    with threadpool_limits(limits=1, user_api="blas"):
        report, predictions = run(fights, history)
        save(report, predictions)


if __name__ == "__main__":
    main()
