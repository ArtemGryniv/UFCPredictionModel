"""Screen CatBoost and additive logistic splines on development years only."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.metadata import version
import json

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from database.connection import get_engine
from training.data import HOLDOUT_START, dataset_hash
from training.experiment_data import load_development
from training.experiments import evaluate, smoothed_folds
from training.model_comparison import LAYOUTS
from training.representations import matchup_features, orient
from training.tuning import OUTPUT as REFERENCE, YEARS


OUTPUT = REFERENCE.parent / "phase6-alternatives"
CAT_DEFAULTS = dict(random_seed=42, thread_count=2, verbose=False, allow_writing_files=False,
                    loss_function="Logloss", learning_rate=0.05)
GRID = {
    "CatBoost": [
        dict(depth=2, iterations=200, l2_leaf_reg=5),
        dict(depth=4, iterations=150, l2_leaf_reg=10),
        dict(depth=6, iterations=120, l2_leaf_reg=20),
    ],
    "GAM": [
        dict(n_knots=3, C=0.001),
        dict(n_knots=3, C=0.01),
        dict(n_knots=5, C=0.001),
        dict(n_knots=5, C=0.01),
    ],
}


def make_model(family, params):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if family == "CatBoost":
        from catboost import CatBoostClassifier

        classifier = CatBoostClassifier(**CAT_DEFAULTS, **params)
    elif family == "GAM":
        steps.extend([
            ("splines", SplineTransformer(n_knots=params["n_knots"], degree=3,
                                          knots="uniform", include_bias=True)),
            ("scale", StandardScaler()),
        ])
        classifier = LogisticRegression(C=params["C"], max_iter=2000, random_state=42)
    else:
        raise ValueError(f"Unknown family {family}")
    return Pipeline([*steps, ("classifier", classifier)])


def options():
    for family, grid in GRID.items():
        for layout, fields in LAYOUTS.items():
            for index, params in enumerate(grid):
                key = f"{family[0]}{len(fields)}_{index}"
                yield key, family, layout, params


def fit(folds, option):
    key, family, layout, params = option
    parts = []
    result = evaluate(
        folds, LAYOUTS[layout], orient=orient, symmetrize=True,
        estimator=partial(make_model, family, params), out_of_fold=parts,
    )
    print(key, "finished", flush=True)
    rows = [{"option": key, "family": family, "layout": layout, **fold} for fold in result["yearly"]]
    return rows, pd.concat(parts, verify_integrity=True)


def screen(fights, history, output=OUTPUT):
    cutoff = pd.Timestamp(HOLDOUT_START)
    if (fights.DATE >= cutoff).any() or (history.as_of_date >= cutoff).any():
        raise ValueError("Holdout data cannot enter the search.")
    reference = json.loads((REFERENCE / "results.json").read_text())
    if dataset_hash(fights) != reference["fight_hash"]:
        raise ValueError("Phase 6.5 and 6.6 require the same development fights.")
    folds = smoothed_folds(fights, history, 2, years=YEARS, build_features=matchup_features)
    predictions = pd.concat([valid[["URL", "DATE", "TARGET"]] for _, _, valid in folds]).set_index("URL")
    search = []
    settings = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for option, (rows, paired) in zip(options(), pool.map(partial(fit, folds), options()), strict=True):
            key, family, layout, params = option
            search.extend(rows)
            settings[key] = dict(family=family, layout=layout, parameters=params)
            predictions[key] = paired["forward"]
    if predictions.isna().any().any():
        raise ValueError("Incomplete candidate predictions.")
    metadata = {
        "settings": settings, "cat_defaults": CAT_DEFAULTS, "layouts": LAYOUTS,
        "smoothing": 2, "fight_hash": reference["fight_hash"],
        "versions": {pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "catboost")},
    }
    output.mkdir(exist_ok=True, parents=True)
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame(search).to_csv(output / "search.csv", index=False)
    predictions.to_csv(output / "candidates.csv")


def main():
    with get_engine().connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        fights, history = load_development(conn)
    with threadpool_limits(limits=1, user_api="blas"):
        screen(fights, history)


if __name__ == "__main__":
    main()
