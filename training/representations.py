"""Compare four matchup representations under the E068 walk-forward protocol."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.ablation import ALL
from training.diagnostics import check_predictions, comparisons, generalization
from training.experiment_data import fighter_sides, load_development
from training.experiments import OUTPUT, evaluate, smoothed_folds
from training.walk_forward import METRICS


DESTINATION = OUTPUT / "representations"
INDIVIDUAL = tuple(prefix + field for prefix in ("a_", "b_") for field in ALL)
INTERACTIONS = (
    "wrestling_threat", "striking_threat", "knockdown_threat",
    "submission_threat", "reach_volume", "age_inactivity",
)
LAYOUTS = {
    "Differences": ALL,
    "Individual stats": INDIVIDUAL,
    "Individual + differences": INDIVIDUAL + ALL,
    "Differences + interactions": ALL + INTERACTIONS,
}


def threats(a, b):
    """Directional products. Missing inputs remain missing for fold-local imputation."""
    return pd.DataFrame({
        "wrestling_threat": a.takedowns_per_15 * (1 - b.takedown_defense),
        "striking_threat": a.sig_strike_accuracy * (1 - b.sig_strike_defense),
        "knockdown_threat": a.knockdowns_per_15 * b.knockdowns_suffered_per_15,
        "submission_threat": a.submission_attempts_per_15 * b.submission_loss_rate,
        "reach_volume": (a.reach_inches - b.reach_inches).clip(lower=0) * a.sig_strikes_attempted_per_min,
        "age_inactivity": (a.age_years - 30) * a.days_since_last_fight / 365.25,
    })


def matchup_features(fights, history, fields=ALL):
    a, b = fighter_sides(fights, history, fields)
    interactions = threats(a, b) - threats(b, a)
    return pd.concat([a.add_prefix("a_"), b.add_prefix("b_"), a - b, interactions], axis=1)


def orient(frame, fields):
    """Swap fighter columns and negate only directional differences."""
    forward = frame[list(fields)]
    swapped = {}
    for field in fields:
        if field.startswith("a_"):
            swapped[field] = forward["b_" + field[2:]]
        elif field.startswith("b_"):
            swapped[field] = forward["a_" + field[2:]]
        else:
            swapped[field] = -forward[field]
    reverse = pd.DataFrame(swapped, index=frame.index)

    x = np.concatenate([forward.to_numpy(), reverse.to_numpy()])
    y = frame.TARGET.to_numpy()
    return x, np.concatenate([y, 1 - y])


def run(fights, history):
    folds = smoothed_folds(fights, history, 2, build_features=matchup_features)
    validation = pd.concat([valid[["URL", "DATE", "TARGET"]] for _, _, valid in folds])
    predictions = validation.set_index("URL")
    trials = []
    for index, (name, fields) in enumerate(LAYOUTS.items()):
        key = f"R{index:02}"
        parts = []
        symmetrize = fields in (INDIVIDUAL, INDIVIDUAL + ALL)
        result = evaluate(folds, fields, out_of_fold=parts, orient=orient, symmetrize=symmetrize)
        result["symmetrize"] = symmetrize
        result.update(id=key, name=name, smoothing=2)
        trials.append(result)
        paired = pd.concat(parts, verify_integrity=True)
        predictions[key] = paired["forward"]
        predictions[key + "_reverse"] = paired["reverse"]

    report = {"validation_fights": len(validation), "reference": "E068", "experiments": trials}
    predictions = predictions.reset_index()
    check_predictions(predictions, report)
    return report, predictions


def verify_reference(predictions):
    original = pd.read_csv(OUTPUT / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    pd.testing.assert_frame_equal(predictions.iloc[:, :3], original.iloc[:, :3], check_dtype=False)
    for suffix in ("", "_reverse"):
        np.testing.assert_allclose(predictions["R00" + suffix], original["E068" + suffix], atol=1e-10, rtol=0)


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)

    with threadpool_limits(limits=1):
        report, predictions = run(fights, history)
        verify_reference(predictions)
        paired = comparisons(predictions, baseline_only=True)

    DESTINATION.mkdir(exist_ok=True)
    (DESTINATION / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    predictions.to_csv(DESTINATION / "predictions.csv", index=False)
    paired.to_csv(DESTINATION / "comparisons.csv", index=False)
    summary = generalization(report)
    for metric in METRICS:
        summary[metric] = [trial[metric] for trial in report["experiments"]]
    summary.to_csv(DESTINATION / "summary.csv", index=False)
    print(summary[["id", "name", *METRICS, "gap_accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
