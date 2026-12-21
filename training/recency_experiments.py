"""Compare time decay and trends against both Phase 6.7 reference models."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.ablation import ALL
from training.adjusted_experiments import EXPANDED, OUTPUT as REFERENCE, audit, evaluate_trial
from training.adjusted_history import build_adjusted_history
from training.aggregation import build_fighter_bout_stats
from training.data import HOLDOUT_START, dataset_hash
from training.diagnostics import check_predictions, comparisons, generalization, holm
from training.experiment_data import differences, load_development
from training.experiments import smoothed_folds
from training.performance import KEYS
from training.recency import HALF_LIVES, TRENDS, TREND_HALF_LIFE, UNITS, blend_rates, build_recency_history
from training.walk_forward import METRICS


OUTPUT = REFERENCE.parent / "phase6-recency"
BASES = {"T01": ALL, "A03": EXPANDED}
RECENT = tuple(f"recent_{years}_{name}" for years in HALF_LIVES for name in UNITS)


def configurations(base):
    fields = BASES[base]
    prefix = "D" if base == "T01" else "E"
    yield base, "Career reference", fields
    yield prefix + "0", "Trends", fields + TRENDS
    for years in HALF_LIVES:
        weighted = tuple(f"recent_{years}_{name}" if name in UNITS else name for name in fields)
        yield prefix + str(years), f"{years}y decay", weighted
        yield prefix + str(years) + "T", f"{years}y decay + trends", weighted + TRENDS


def recency_differences(fights, history, fields):
    if tuple(fields) != ALL:
        raise ValueError("Unexpected baseline layout.")
    return differences(fights, blend_rates(history), EXPANDED + RECENT + TRENDS)


def run(fights, history, bouts):
    reference = json.loads((REFERENCE / "results.json").read_text())
    if dataset_hash(fights) != reference["fight_hash"]:
        raise ValueError("Expected the Phase 6.7 sample.")
    original = pd.read_csv(REFERENCE / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    check_predictions(original, reference)
    coverage = audit(bouts, history)
    combined = history.copy()
    for extra in [build_adjusted_history(bouts, history), build_recency_history(bouts)]:
        combined = combined.merge(extra, on=KEYS, how="inner", validate="one_to_one")
        if len(combined) != len(history):
            raise ValueError("Incomplete fighter-day coverage.")
    folds = smoothed_folds(fights, combined, 2, build_features=recency_differences)
    predictions = original[["URL", "DATE", "TARGET"]].copy()
    trials = []
    for base in BASES:
        baseline = next(t for t in reference["experiments"] if t["id"] == base)
        regularization = {fold["year"]: fold["C"] for fold in baseline["yearly"]}
        for key, name, fields in configurations(base):
            result, paired = evaluate_trial(folds, fields, regularization)
            trials.append({"id": key, "name": name, "base": base, **result})
            np.testing.assert_array_equal(paired.index, predictions.URL)
            predictions[key] = paired.forward.to_numpy()
            predictions[key + "_reverse"] = paired.reverse.to_numpy()
            if key == base:
                for column in [base, base + "_reverse"]:
                    np.testing.assert_allclose(predictions[column], original[column], rtol=0, atol=1e-10)
            print(key, name, result["accuracy"], result["log_loss"], flush=True)
    report = {
        "experiments": trials, "audit": coverage, "fight_hash": reference["fight_hash"],
        "validation_fights": len(predictions), "development_fights": len(fights),
        "holdout_start": HOLDOUT_START.isoformat(), "half_lives_years": HALF_LIVES,
        "trend_half_life": TREND_HALF_LIFE, "rate_units": UNITS,
        "smoothing_defaults": reference["smoothing_defaults"], "smoothing_multiplier": 2,
    }
    check_predictions(predictions, report)
    return report, predictions


def save(report, predictions, output=OUTPUT):
    summary = generalization(report)
    trials = report["experiments"]
    summary["base"] = [trial["base"] for trial in trials]
    summary["inputs"] = [len(trial["fields"]) for trial in trials]
    for metric in METRICS:
        summary[metric] = [trial[metric] for trial in trials]
    yearly = []
    for trial in trials:
        for fold in trial["yearly"]:
            yearly.append({"id": trial["id"], **fold})

    tables = []
    for base in BASES:
        columns = ["URL", "DATE", "TARGET"]
        for key, _, _ in configurations(base):
            columns.extend([key, key + "_reverse"])
        tables.append(comparisons(predictions[columns], baseline_only=True))
    paired = pd.concat(tables, ignore_index=True)
    paired["holm_p"] = holm(paired.p)
    output.mkdir(exist_ok=True, parents=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, table in [("summary", summary), ("yearly_metrics", pd.DataFrame(yearly)),
                        ("predictions", predictions), ("comparisons", paired)]:
        table.to_csv(output / f"{name}.csv", index=False)


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
        bouts = build_fighter_bout_stats(conn, before=HOLDOUT_START)
    with threadpool_limits(limits=1, user_api="blas"):
        report, predictions = run(fights, history, bouts)
        save(report, predictions)


if __name__ == "__main__":
    main()
