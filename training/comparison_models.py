"""Fresh, fixed-parameter classifiers for the Phase 6.4 walk-forward comparison."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from training.baseline import make_pipeline


PARAMETERS = {
    "logistic": make_pipeline().named_steps["classifier"].get_params(),
    "forest": {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_leaf": 10,
        "max_features": "sqrt",
        "random_state": 42,
        "n_jobs": 2,
    },
    "xgboost": {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 5,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": 2,
    },
}


def make_model(kind):
    """Construct an unfitted pipeline so each fold learns its own medians."""
    if kind == "logistic":
        return make_pipeline()

    if kind == "forest":
        classifier = RandomForestClassifier(**PARAMETERS[kind])
    elif kind == "xgboost":
        from xgboost import XGBClassifier

        classifier = XGBClassifier(**PARAMETERS[kind])
    else:
        raise ValueError(f"Unknown comparison model: {kind}")

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", classifier),
    ])
