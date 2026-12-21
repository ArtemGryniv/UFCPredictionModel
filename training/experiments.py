"""Run the Phase 6.3 development experiments with python -m training.experiments."""
import json
import platform

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from database.models import EXPANDED_VERSION
from model_config import FEATURE_COLUMNS, PROJECT_ROOT
from training.ablation import ALL, BASE, GROUPS, ablations, select_features
from training.data import HOLDOUT_START, dataset_hash, get_training_data
from training.experiment_data import differences, load_development
from training.reduction import correlations, pipeline
from training.smoothing import DEFAULT_STRENGTHS, RateSmoother
from training.walk_forward import METRICS, score, yearly_splits


OUTPUT = PROJECT_ROOT / "artifacts" / "phase6-experiments"
REFERENCE = PROJECT_ROOT / "artifacts" / "phase6-postgres-baseline" / "walk_forward.json"


def mirrored(frame, fields):
    x = frame[list(fields)].to_numpy(dtype=float)
    y = frame["TARGET"].to_numpy()
    return np.concatenate([x, -x]), np.concatenate([y, 1 - y])


def metrics(y, p):
    result = score(y, p)
    return {metric: result[metric] for metric in METRICS}


def paired_probabilities(model, x, *, symmetrize):
    probabilities = model.predict_proba(x)[:, 1].astype(float, copy=False)
    if not symmetrize:
        return probabilities

    # Independent fighter columns can leave a small order bias at solver convergence.
    forward, reverse = np.split(probabilities, 2)
    average = (forward + (1 - reverse)) / 2
    return np.concatenate([average, 1 - average])


def evaluate(folds, fields, *, C=1.0, variance=None, out_of_fold=None,
             orient=mirrored, symmetrize=False, estimator=None):
    """A mapping of year to fields supports selection using previous years only."""
    yearly = []
    targets = []
    predictions = []
    for year, train, valid in folds:
        columns = fields[year] if isinstance(fields, dict) else fields
        x, y = orient(train, columns)
        model = estimator() if estimator is not None else pipeline(C=C, variance=variance)
        model.fit(x, y)
        test, actual = orient(valid, columns)
        p = paired_probabilities(model, test, symmetrize=symmetrize)
        np.testing.assert_allclose(p[:len(valid)] + p[len(valid):], 1, atol=1e-8)
        if out_of_fold is not None:
            # Keep both orientations together so exact threshold ties are reproducible.
            out_of_fold.append(pd.DataFrame({
                "forward": p[:len(valid)], "reverse": p[len(valid):],
            }, index=valid["URL"]))

        training = metrics(y, paired_probabilities(model, x, symmetrize=symmetrize))
        validation = metrics(actual, p)
        targets.append(actual)
        predictions.append(p)
        yearly.append({
            "year": year, "training_fights": len(train), "validation_fights": len(valid),
            "features": len(columns), "dimensions": int(model["classifier"].n_features_in_),
            **validation,
            **{f"train_{key}": training[key] for key in METRICS},
            **{f"gap_{key}": training[key] - validation[key] for key in METRICS},
        })

    pooled = metrics(np.concatenate(targets), np.concatenate(predictions))
    settings = {"C": C, "variance": variance} if estimator is None else {}
    return {"fields": fields, **settings, "yearly": yearly, **pooled}


def verify_baseline(raw, original, result):
    """Stop before any comparisons if the stored v1 baseline cannot be reproduced."""
    subset = raw[["URL", "DATE", "TARGET", *BASE]].copy()
    subset.columns = ["URL", "DATE", "TARGET", *FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(subset, original, check_dtype=False, check_exact=True)
    reference = json.loads(REFERENCE.read_text())
    if dataset_hash(original) != reference["dataset_sha256"]:
        raise ValueError("Development data changed. Review and update the reference first.")
    expected = reference["windows"]["expanding"]
    for actual, saved in zip(result["yearly"], expected["folds"], strict=True):
        if actual["year"] != saved["year"]:
            raise ValueError("Unexpected validation year.")
        for metric in METRICS:
            np.testing.assert_allclose(actual[metric], saved[metric], atol=1e-10, rtol=0)
    for metric in METRICS:
        np.testing.assert_allclose(result[metric], expected["pooled"][metric], atol=1e-10, rtol=0)


def smoothed_folds(fights, history, scale, *, years=None, build_features=differences):
    strengths = {key: value * scale for key, value in DEFAULT_STRENGTHS.items()}
    folds = []
    splits = yearly_splits(fights) if years is None else yearly_splits(fights, years)
    for year, train, valid in splits:
        cutoff = pd.Timestamp(year, 1, 1)
        prior = history.loc[history.as_of_date < cutoff]
        available = history.loc[history.as_of_date.dt.year <= year]
        smoother = RateSmoother(**strengths).fit(prior, cutoff=cutoff)
        transformed = smoother.transform(available)
        pair = []
        for frame in (train, valid):
            pair.append(frame.join(build_features(frame, transformed, ALL)))
        folds.append((year, *pair))
    return folds


def selection_path(full, removed):
    """Weight earlier losses by bout count. The first validation year uses all fields."""
    path = {}
    sums = dict.fromkeys(ALL, 0.0)
    count = 0
    for index, fold in enumerate(full["yearly"]):
        path[fold["year"]] = select_features(sums) if count else ALL
        count += fold["validation_fights"]
        for field in ALL:
            other = removed[field]["yearly"][index]
            change = other["log_loss"] - fold["log_loss"]
            sums[field] += change * fold["validation_fights"]
    deltas = {field: value / count for field, value in sums.items()}
    return path, deltas


def run(connection):
    fights, history = load_development(connection)
    raw = fights.join(differences(fights, history, ALL))
    folds = list(yearly_splits(raw))
    experiments = []
    probabilities = {}

    def record(name, kind, fields, *, data=folds, smoothing=0, **options):
        predictions = []
        result = evaluate(data, fields, out_of_fold=predictions, **options)
        result.update(id=f"E{len(experiments) + 1:03}", name=name, kind=kind, smoothing=smoothing)
        paired = pd.concat(predictions, verify_integrity=True)
        probabilities[result["id"]] = paired["forward"]
        probabilities[result["id"] + "_reverse"] = paired["reverse"]
        experiments.append(result)
        return result

    baseline = record("Original six", "Reference", BASE)
    verify_baseline(raw, get_training_data(connection), baseline)
    print("Verified baseline in every fold", baseline["accuracy"], baseline["log_loss"], flush=True)
    full = record("All 40", "Reference", ALL)
    removed = {}
    for name, fields in ablations():
        single = len(fields) == len(ALL) - 1
        result = record(name, "Individual" if single else "Group", fields)
        if single:
            field, = set(ALL) - set(fields)
            removed[field] = result

    path, deltas = selection_path(full, removed)
    selected = select_features(deltas)
    record("Rolling selection", "Selection", path)
    for C in (0.001, 0.01, 0.1, 10):
        record(f"All 40, C={C}", "Regularization", ALL, C=C)
    for variance in (0.8, 0.9, 0.95, 0.99):
        record(f"PCA {variance:.0%}", "PCA", ALL, variance=variance)
    for scale in (0.5, 1, 2):
        smooth = smoothed_folds(fights, history, scale)
        record(f"Smoothing {scale}x", "Smoothing", ALL, data=smooth, smoothing=scale)
        if scale == 1:
            record("Smoothing + PCA 95%", "PCA", ALL, data=smooth, smoothing=scale, variance=0.95)

    selection = []
    for group, fields in GROUPS.items():
        for field in fields:
            trial = removed[field]
            selection.append({
                "feature": field, "group": group, "experiment": trial["id"],
                "loss_change": deltas[field], "accuracy_change": trial["accuracy"] - full["accuracy"],
                "years_helpful": sum(a["log_loss"] > b["log_loss"]
                                     for a, b in zip(trial["yearly"], full["yearly"])),
                "selected": field in selected,
            })

    validation = pd.concat([valid[["URL", "DATE", "TARGET"]] for _, _, valid in folds])
    oof = validation.set_index("URL").join(pd.DataFrame(probabilities), validate="one_to_one")
    if oof.isna().any().any():
        raise ValueError("Incomplete out-of-fold predictions.")

    report = {
        "model": "Logistic regression", "feature_version": EXPANDED_VERSION,
        "holdout_start": HOLDOUT_START.isoformat(), "development_fights": len(raw),
        "validation_fights": sum(len(valid) for _, _, valid in folds),
        "data_hash": dataset_hash(raw), "smoothing_defaults": DEFAULT_STRENGTHS,
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "correlations": correlations(raw[list(ALL)]), "selection": selection,
        "experiments": experiments,
    }
    return report, oof.reset_index()


def save(report, oof, output=OUTPUT):
    output.mkdir(exist_ok=True, parents=True)
    oof.to_csv(output / "predictions.csv", index=False, date_format="%Y-%m-%d")
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = []
    yearly = []
    for trial in report["experiments"]:
        row = {k: v for k, v in trial.items() if k not in ("fields", "yearly")}
        sizes = [fold["features"] for fold in trial["yearly"]]
        row.update(min_features=min(sizes), max_features=max(sizes))
        summary.append(row)
        for fold in trial["yearly"]:
            yearly.append({"id": trial["id"], "name": trial["name"], **fold})

    for name, rows in [("experiments", summary), ("yearly_metrics", yearly),
                       ("feature_selection", report["selection"]), ("correlations", report["correlations"])]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


def main():
    with get_engine().connect() as connection, threadpool_limits(limits=1):
        connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        report, oof = run(connection)
    save(report, oof)
    best = min(report["experiments"], key=lambda row: row["log_loss"])
    print(len(report["experiments"]), "experiments. Lowest log loss", best["name"], best["log_loss"])


if __name__ == "__main__":
    main()
