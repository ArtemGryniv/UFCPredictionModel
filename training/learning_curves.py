"""Compare training window sizes with the 2025 validation cohort fixed."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.ablation import ALL
from training.data import dataset_hash
from training.experiment_data import differences, load_development
from training.experiments import OUTPUT, evaluate, smoothed_folds
from training.walk_forward import METRICS, VALIDATION_YEARS, yearly_splits


def learning_curves(fights, history, report):
    year = VALIDATION_YEARS[-1]
    raw = fights.join(differences(fights, history, ALL))
    if dataset_hash(raw) != report["data_hash"]:
        raise ValueError("Re-run experiments before comparing training sizes.")
    rows = []
    for window in (1, 2, 5, 10, None):
        start = year - window if window else raw.DATE.min().year
        bouts = fights.loc[fights.DATE.dt.year >= start]
        days = history.loc[history.as_of_date.dt.year >= start]
        folds = {0: list(yearly_splits(raw, (year,), window))}
        for trial in report["experiments"]:
            scale = trial["smoothing"]
            if scale not in folds:
                folds[scale] = smoothed_folds(bouts, days, scale, years=(year,))
            fields = trial["fields"]
            if isinstance(fields, dict):
                fields = fields[str(year)]
            result = evaluate(folds[scale], fields, C=trial["C"], variance=trial["variance"])
            fold = result["yearly"][0]
            if window is None:
                for key in METRICS:
                    np.testing.assert_allclose(fold[key], trial["yearly"][-1][key], atol=1e-10, rtol=0)
            rows.append({"id": trial["id"], "start_year": start, **fold})
    return pd.DataFrame(rows)


def main():
    report = json.loads((OUTPUT / "results.json").read_text())
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
    with threadpool_limits(limits=1):
        curves = learning_curves(fights, history, report)
    curves.to_csv(OUTPUT / "learning_curves.csv", index=False)
    print(len(curves), "fits verified. Validation fights per fit", curves.validation_fights.unique())


if __name__ == "__main__":
    main()
