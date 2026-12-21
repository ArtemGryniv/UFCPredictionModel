"""Freeze A03 regularization and optional symmetric logit scaling on development data."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.adjusted_experiments import EXPANDED, OUTPUT as REFERENCE, audit, evaluate_trial, expanded_differences
from training.adjusted_history import build_adjusted_history
from training.aggregation import build_fighter_bout_stats
from training.data import HOLDOUT_START, dataset_hash
from training.experiment_data import load_development
from training.experiments import metrics, smoothed_folds
from training.performance import KEYS
from training.tuning import YEARS
from training.walk_forward import VALIDATION_YEARS


OUTPUT = REFERENCE.parent / "phase7-selection"
GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
SCALE_BOUNDS = (0.01, 10.0)
RULE = (
    "Choose C by minimum prior pooled out-of-fold log loss from 2016, preferring smaller C on ties. "
    "Fit positive logit scaling on the same earlier predictions. Use scaling only if pooled "
    "2019-2025 walk-forward log loss improves. Refit the selected strategy on all development folds."
)


def fit_scale(logits, labels):
    """Minimize convex logistic loss without an intercept, preserving fighter-order symmetry."""
    def derivative(scale):
        return np.dot(logits, expit(scale * logits) - labels)

    low, high = SCALE_BOUNDS
    if np.all(logits == 0):
        return 1.0
    if derivative(low) >= 0:
        return low
    if derivative(high) <= 0:
        return high
    return float(brentq(derivative, low, high))


def choose(candidates, year):
    if year not in (*VALIDATION_YEARS, HOLDOUT_START.year):
        raise ValueError("Invalid selection year.")
    prior = candidates[candidates.DATE.dt.year < year]
    if set(prior.DATE.dt.year) != set(range(YEARS[0], year)):
        raise ValueError("Incomplete prior years.")
    y = prior.TARGET.to_numpy()
    losses = {}
    for c in GRID:
        p = prior[f"C{c:g}"].to_numpy()
        if not ((p > 0) & (p < 1)).all():
            raise ValueError("Invalid candidate probabilities.")
        losses[c] = -np.log(np.where(y == 1, p, 1 - p)).mean()
    best = min(losses, key=losses.get)
    logits = logit(prior[f"C{best:g}"].to_numpy())
    return best, fit_scale(logits, y)


def scores(frame, method):
    y = frame.TARGET.to_numpy()
    p = np.r_[frame[method], frame[method + "_reverse"]]
    return {"method": method, "validation_fights": len(frame), **metrics(np.r_[y, 1 - y], p)}


def select(candidates):
    if not candidates.URL.is_unique or not candidates.DATE.dt.year.isin(YEARS).all():
        raise ValueError("Expected unique development bouts.")
    if not candidates.TARGET.isin([0, 1]).all():
        raise ValueError("Invalid outcome.")
    annual = []
    parts = []
    for year in VALIDATION_YEARS:
        c, scale = choose(candidates, year)
        current = candidates.loc[candidates.DATE.dt.year == year]
        frame = current[["URL", "DATE", "TARGET"]].copy()
        frame["raw"] = current[f"C{c:g}"]
        frame["raw_reverse"] = 1 - frame.raw
        frame["scaled"] = expit(scale * logit(frame.raw))
        frame["scaled_reverse"] = 1 - frame.scaled
        parts.append(frame)
        for method in ("raw", "scaled"):
            annual.append({"year": year, "C": c, "scale": scale, **scores(frame, method)})

    predictions = pd.concat(parts, ignore_index=True)
    raw, scaled = [scores(predictions, method) for method in ("raw", "scaled")]
    use_scale = scaled["log_loss"] < raw["log_loss"]
    c, scale = choose(candidates, HOLDOUT_START.year)
    selection = {
        "C": c, "scale": scale if use_scale else 1.0, "calibration": "scaled" if use_scale else "raw",
        "grid": GRID, "scale_bounds": SCALE_BOUNDS, "rule": RULE, "feature_order": EXPANDED,
        "holdout_start": HOLDOUT_START.isoformat(), "smoothing_multiplier": 2,
        "development_metrics": scaled if use_scale else raw,
    }
    return selection, predictions, pd.DataFrame(annual), pd.DataFrame([raw, scaled])


def run(fights, history, bouts, output=OUTPUT):
    cutoff = pd.Timestamp(HOLDOUT_START)
    for dates in (fights.DATE, history.as_of_date, bouts.event_date):
        if dates.isna().any() or (dates >= cutoff).any():
            raise ValueError("Only dated development observations are permitted.")
    reference = json.loads((REFERENCE / "results.json").read_text())
    if dataset_hash(fights) != reference["fight_hash"]:
        raise ValueError("Expected the same development sample as A03.")
    coverage = audit(bouts, history)
    adjusted = build_adjusted_history(bouts, history)
    combined = history.merge(adjusted, on=KEYS, how="inner", validate="one_to_one")
    if len(combined) != len(history):
        raise ValueError("Incomplete adjusted history.")
    folds = smoothed_folds(fights, combined, 2, years=YEARS, build_features=expanded_differences)
    candidates = pd.concat([valid[["URL", "DATE", "TARGET"]] for _, _, valid in folds], ignore_index=True)
    for c in GRID:
        _, paired = evaluate_trial(folds, EXPANDED, dict.fromkeys(YEARS, c))
        np.testing.assert_array_equal(paired.index, candidates.URL)
        np.testing.assert_allclose(paired.forward + paired.reverse, 1, rtol=0, atol=1e-10)
        candidates[f"C{c:g}"] = paired.forward.to_numpy()

    original = pd.read_csv(REFERENCE / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    baseline = next(t for t in reference["experiments"] if t["id"] == "A03")
    for fold in baseline["yearly"]:
        current = candidates.loc[candidates.DATE.dt.year == fold["year"]]
        expected = original.loc[original.DATE.dt.year == fold["year"]]
        np.testing.assert_array_equal(current.URL, expected.URL)
        np.testing.assert_allclose(current[f"C{fold['C']:g}"], expected.A03, rtol=0, atol=1e-10)

    selection, predictions, annual, summary = select(candidates)
    selection.update(fight_hash=reference["fight_hash"], development_fights=len(fights), audit=coverage)
    output.mkdir(exist_ok=True, parents=True)
    for name, table in [("candidates", candidates), ("predictions", predictions),
                        ("yearly_metrics", annual), ("summary", summary)]:
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "selection.json").write_text(json.dumps(selection, indent=2, allow_nan=False) + "\n")
    print(summary.to_string(index=False))
    print("Selected", selection["calibration"], selection["C"], selection["scale"])


def main():
    with get_engine().connect() as connection:
        connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(connection)
        bouts = build_fighter_bout_stats(connection, before=HOLDOUT_START)
    with threadpool_limits(limits=1, user_api="blas"):
        run(fights, history, bouts)


if __name__ == "__main__":
    main()
