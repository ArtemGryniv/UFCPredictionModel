"""Build the lazy-loaded dashboard data from a frozen release and matching snapshots."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from database.connection import get_engine
from explanations import LABELS
from production_config import MODEL_DIR, MODEL_PATH, PROJECT_ROOT, SELECTION
from training.aggregation import build_fighter_bout_stats
from training.data import dataset_hash
from training.final_model import END, matrix
from training.experiment_data import differences, load_sample
from training.smoothing import DEFAULT_STRENGTHS, RateSmoother


def smoother_for(history, cutoff):
    strengths = {name: 2 * value for name, value in DEFAULT_STRENGTHS.items()}
    return RateSmoother(**strengths).fit(history[history.as_of_date < cutoff], cutoff=cutoff)


def annual_results(fights, history):
    results = []
    years = pd.read_csv(SELECTION.with_name("yearly_metrics.csv"))
    for row in years[years.method == "scaled"].itertuples():
        sample = fights[fights.DATE.dt.year == row.year]
        if len(sample) != row.validation_fights:
            raise ValueError("Validation sample changed")
        cutoff = pd.Timestamp(row.year, 1, 1)
        smoother = smoother_for(history, cutoff)
        rates = differences(sample, smoother.transform(history), ["prior_win_rate"])
        sign = np.sign(rates.prior_win_rate.fillna(0))
        credit = np.where(sign == 0, 0.5, (sign > 0) == sample.TARGET)
        results.append(dict(year=row.year, fights=len(sample), model=row.accuracy, baseline=credit.mean()))
    return results


def main():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    for path, key in [(MODEL_PATH, "artifact"), (SELECTION, "selection")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta[key]["sha256"]:
            raise ValueError(f"Release mismatch for {path}")
    model = joblib.load(MODEL_PATH)
    with get_engine().connect() as connection:
        connection.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_sample(connection, before=END)
        bouts = build_fighter_bout_stats(connection, before=END)
        names = pd.read_sql("SELECT id, name FROM fighters", connection).set_index("id").name
        events = pd.read_sql("""
            SELECT b.fight_url, e.name FROM bouts b JOIN events e ON b.event_id = e.id
        """, connection).set_index("fight_url").name

    cutoff = pd.Timestamp(meta["split"]["cutoff_date"])
    mask = fights.DATE >= cutoff
    if dataset_hash(fights[~mask]) != json.loads(SELECTION.read_text())["fight_hash"]:
        raise ValueError("Development sample changed after model selection")
    smoother = smoother_for(history, cutoff)
    test = fights[mask].copy()
    saved = pd.read_csv(MODEL_DIR / "predictions.csv", parse_dates=["DATE"])
    saved["DATE"] = saved.DATE.astype(test.DATE.dtype)
    pd.testing.assert_frame_equal(test[list(saved.columns[:3])].reset_index(drop=True), saved.iloc[:, :3])
    x = matrix(fights, history, bouts, smoother, evaluation=True).loc[mask]
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], saved.forward, atol=1e-12, rtol=0)
    np.testing.assert_allclose(saved.forward + saved.reverse, 1, atol=1e-12, rtol=0)

    # Shuffle one input per distinct fight. Mirrored duplicates would inflate the sample size.
    importance = permutation_importance(model, x, test.TARGET, scoring="neg_log_loss",
                                        n_repeats=20, random_state=42)
    features = sorted([
        dict(label=LABELS[key], loss=value, spread=spread)
        for key, value, spread in zip(x.columns, importance.importances_mean, importance.importances_std, strict=True)
    ], key=lambda item: -item["loss"])

    records = []
    for row, p in zip(test.itertuples(), saved.forward, strict=True):
        a, b = names[row.a_id], names[row.b_id]
        records.append(dict(date=row.DATE.date().isoformat(), event=events[row.URL],
                            a=a, b=b, probability=p, winner=a if row.TARGET else b))

    report = dict(version=meta["model_version"], years=annual_results(fights, history),
                  features=features, fights=records[::-1])
    output = PROJECT_ROOT / "frontend/src/performance.json"
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(len(records), features[:3], report["years"])


if __name__ == "__main__":
    main()
