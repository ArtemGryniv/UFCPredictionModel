"""Replay yearly selections and evaluate three blends on out-of-fold predictions."""
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from training.alternatives import OUTPUT, REFERENCE, YEARS
from training.diagnostics import check_predictions, comparisons
from training.experiments import metrics
from training.walk_forward import METRICS, VALIDATION_YEARS


BASE = ["T01", "CatBoost", "GAM"]
BLENDS = ["Average", "Weighted", "Stack"]
LABELS = ["URL", "DATE", "TARGET"]


def choose(search, family, year):
    prior = search[(search.family == family) & (search.year < year)]
    expected = list(range(YEARS[0], year))
    scores = {}
    for key, rows in prior.groupby("option", sort=False):
        if rows.year.tolist() != expected:
            raise ValueError("Missing or duplicate search years.")
        scores[key] = np.average(rows.log_loss, weights=rows.validation_fights)
    return min(scores, key=scores.get)


def coefficients(method, x, y):
    """Fit on earlier out-of-fold bouts. Stacking uses log odds with no intercept."""
    equal = np.ones(len(BASE)) / len(BASE)
    if not len(y) or method == "Average":
        return equal
    if method == "Weighted":
        def loss(weights):
            p = np.clip(x @ weights, 1e-12, 1 - 1e-12)
            return -np.mean(np.where(y == 1, np.log(p), np.log1p(-p)))

        result = minimize(
            loss, equal, method="SLSQP", bounds=[(0, 1)] * len(BASE),
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
            options={"ftol": 1e-12, "maxiter": 300},
        )
        if not result.success:
            raise ValueError(result.message)
        return result.x
    if method == "Stack":
        model = LogisticRegression(C=1, fit_intercept=False, max_iter=1000)
        return model.fit(logit(np.clip(x, 1e-8, 1 - 1e-8)), y).coef_[0]
    raise ValueError(method)


def blend(method, x, weights):
    if method == "Stack":
        return expit(logit(np.clip(x, 1e-8, 1 - 1e-8)) @ weights)
    return x @ weights


def add_blends(frame):
    records = []
    for method in BLENDS:
        for year in VALIDATION_YEARS:
            prior = frame[frame.DATE.dt.year < year]
            current = frame.DATE.dt.year == year
            active = method if len(prior) else "Average"
            weights = coefficients(active, prior[BASE].to_numpy(), prior.TARGET.to_numpy())
            p = blend(active, frame.loc[current, BASE].to_numpy(), weights)
            frame.loc[current, method] = p
            frame.loc[current, method + "_reverse"] = 1 - p
            records.append({
                "method": method, "year": year, "earlier_fights": len(prior), "applied": active,
                **dict(zip(BASE, weights.tolist(), strict=True)),
            })
    return pd.DataFrame(records)


def score(frame, name):
    y = frame.TARGET.to_numpy()
    p = np.r_[frame[name], frame[name + "_reverse"]]
    return metrics(np.r_[y, 1 - y], p)


def diversity(frame):
    rows = []
    for a, b in combinations(BASE, 2):
        errors = frame[[a, b]].sub(frame.TARGET, axis=0)
        rows.append({
            "first": a, "second": b, "error_correlation": errors.corr().iloc[0, 1],
            "different_picks": int(((frame[a] - 0.5) * (frame[b] - 0.5) < 0).sum()),
            "mean_probability_distance": (frame[a] - frame[b]).abs().mean(),
        })
    return pd.DataFrame(rows)


def run(output=OUTPUT):
    def read(path):
        return pd.read_csv(path, parse_dates=["DATE"], float_precision="round_trip")

    reference = json.loads((REFERENCE / "results.json").read_text())
    settings = json.loads((output / "settings.json").read_text())
    if reference["fight_hash"] != settings["fight_hash"]:
        raise ValueError("Development sample mismatch.")
    original = read(REFERENCE / "predictions.csv")
    check_predictions(original, reference)
    frame = original[LABELS + ["T01", "T01_reverse"]].copy()
    candidates = read(output / "candidates.csv")
    search = pd.read_csv(output / "search.csv", float_precision="round_trip")
    if not candidates.DATE.dt.year.isin(YEARS).all() or not search.year.isin(YEARS).all():
        raise ValueError("Invalid development year.")
    valid = candidates[candidates.DATE.dt.year.isin(VALIDATION_YEARS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(valid[LABELS], frame[LABELS])

    yearly = []
    trials = []
    for name in BASE[1:]:
        for year in VALIDATION_YEARS:
            key = choose(search, name, year)
            mask = frame.DATE.dt.year == year
            frame.loc[mask, name] = valid.loc[mask, key]
        frame[name + "_reverse"] = 1 - frame[name]

    weights = add_blends(frame)
    baseline = next(t for t in reference["experiments"] if t["id"] == "T01")
    summary = []
    for name in BASE + BLENDS:
        folds = []
        for year, group in frame.groupby(frame.DATE.dt.year):
            fold = {"year": int(year), "validation_fights": len(group), **score(group, name)}
            if name in BASE:
                if name == "T01":
                    source = next(f for f in baseline["yearly"] if f["year"] == year)
                    fold["option"] = str(source["option"])
                else:
                    key = choose(search, name, year)
                    source = search[(search.option == key) & (search.year == year)].iloc[0]
                    fold["option"] = key
                for metric in METRICS:
                    np.testing.assert_allclose(fold[metric], source[metric], atol=1e-10, rtol=0)
                    fold["train_" + metric] = float(source["train_" + metric])
                    fold["gap_" + metric] = fold["train_" + metric] - fold[metric]
            folds.append(fold)
            yearly.append({"id": name, **fold})

        pooled = score(frame, name)
        trials.append({"id": name, "yearly": folds, **pooled})
        row = {"id": name, **pooled}
        if name in BASE:
            for key in ("train_accuracy", "gap_accuracy"):
                row[key] = np.mean([fold[key] for fold in folds])
        summary.append(row)

    report = {
        "reference": "T01", "validation_fights": len(frame), "experiments": trials,
        "fight_hash": settings["fight_hash"], "inputs": BASE,
        "selection": "Lowest prior pooled log loss within each family, starting in 2016",
        "stack": "Logistic on logits, no intercept, C=1. All blends use equal probabilities in 2019.",
    }
    check_predictions(frame, report)
    tables = {
        "summary": pd.DataFrame(summary), "yearly_metrics": pd.DataFrame(yearly),
        "predictions": frame, "weights": weights, "diversity": diversity(frame),
        "comparisons": comparisons(frame, baseline_only=True),
    }
    for filename, table in tables.items():
        table.to_csv(output / f"{filename}.csv", index=False)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
