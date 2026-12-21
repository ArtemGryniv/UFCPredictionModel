"""Fold-local logistic regression with optional principal component analysis."""
from itertools import combinations

from sklearn.decomposition import PCA

from training.baseline import make_pipeline


def pipeline(*, C=1.0, variance=None):
    """Fit the returned pipeline on one training fold, including all preprocessing."""
    model = make_pipeline()
    model.set_params(classifier__C=C)
    if variance is not None:
        if not 0 < variance < 1:
            raise ValueError("PCA variance must be a fraction strictly between zero and one.")
        pca = PCA(n_components=variance, svd_solver="full")
        model.steps.insert(-1, ("pca", pca))

    return model


def correlations(features):
    """Report strong Pearson correlations using pairwise observed differences."""
    matrix = features.corr()
    pairs = []
    for first, second in combinations(matrix.columns, 2):
        value = float(matrix.at[first, second])
        if abs(value) >= 0.7:
            pairs.append({"first": first, "second": second, "correlation": value})

    return sorted(pairs, key=lambda pair: abs(pair["correlation"]), reverse=True)
