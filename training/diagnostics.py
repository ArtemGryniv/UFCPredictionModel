"""Recompute paired development diagnostics from saved predictions without refitting."""
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from training.experiments import OUTPUT, metrics
from training.walk_forward import METRICS, VALIDATION_YEARS


DRAWS = 10_000
SEED = 6311


def holm(p_values):
    """Control family-wise error across the full set of accuracy comparisons."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def mcnemar(wins, losses):
    """Exact two-sided binomial test among discordant predictions."""
    if wins + losses == 0:
        return 1.0
    return float(binomtest(wins, wins + losses, 0.5).pvalue)


def check_predictions(frame, report):
    ids = [trial["id"] for trial in report["experiments"]]
    columns = [column for key in ids for column in (key, key + "_reverse")]
    if list(frame.columns) != ["URL", "DATE", "TARGET", *columns]:
        raise ValueError("Prediction columns do not match experiments.")
    if len(frame) != report["validation_fights"] or not frame.URL.is_unique:
        raise ValueError("Expected one prediction row per validation bout.")
    if frame.isna().any().any() or not frame.TARGET.isin([0, 1]).all():
        raise ValueError("Missing predictions or invalid target.")
    if not frame.DATE.dt.year.isin(VALIDATION_YEARS).all():
        raise ValueError("Only development validation years are permitted.")
    if not ((frame[columns] >= 0) & (frame[columns] <= 1)).all().all():
        raise ValueError("Invalid probabilities.")

    # Reconstruct mirrored scores for parity, but test each bout only once.
    for trial in report["experiments"]:
        for fold in trial["yearly"]:
            rows = frame.loc[frame.DATE.dt.year == fold["year"]]
            if len(rows) != fold["validation_fights"]:
                raise ValueError("Fold size mismatch.")
            p = rows[trial["id"]].to_numpy()
            y = rows.TARGET.to_numpy()
            reverse = rows[trial["id"] + "_reverse"].to_numpy()
            np.testing.assert_allclose(p + reverse, 1, atol=1e-8, rtol=0)
            observed = metrics(np.r_[y, 1 - y], np.r_[p, reverse])
            for key in METRICS:
                np.testing.assert_allclose(observed[key], fold[key], rtol=0, atol=1e-10)


def bootstrap(dates, values, *, draws=DRAWS, seed=SEED):
    """Resample whole event dates within years, keeping all model pairs aligned."""
    days, inverse, counts = np.unique(dates, return_inverse=True, return_counts=True)
    totals = np.zeros((len(days), values.shape[1]))
    np.add.at(totals, inverse, values)
    years = pd.DatetimeIndex(days).year
    rng = np.random.default_rng(seed)
    weights = np.zeros((draws, len(days)))
    for year in np.unique(years):
        mask = years == year
        n = int(mask.sum())
        weights[:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    return (weights @ totals) / (weights @ counts)[:, None]


def comparisons(frame, *, baseline_only=False):
    ids = list(frame.columns[3::2])
    pairs = [(i, 0) for i in range(1, len(ids))]
    if not baseline_only:
        pairs.extend((i, 1) for i in range(2, len(ids)))
        # Additional head-to-head contrasts for default smoothing, PCA and double smoothing.
        for candidate, reference in [("E067", "E066"), ("E068", "E066"), ("E067", "E068")]:
            pairs.append((ids.index(candidate), ids.index(reference)))

    forward = frame[ids].to_numpy()
    reverse = frame[[key + "_reverse" for key in ids]].to_numpy()
    truth = frame.TARGET.to_numpy()[:, None]
    # Match the historical mirrored scoring protocol with one contribution per fight.
    hit_a = (forward >= 0.5) == truth
    hit_b = (reverse >= 0.5) == (1 - truth)
    correct = (hit_a.astype(float) + hit_b) / 2
    losses = np.zeros_like(forward)
    brier = np.zeros_like(forward)
    for p, target in [(forward, truth), (reverse, 1 - truth)]:
        confidence = np.where(target == 1, p, 1 - p)
        losses -= np.log(np.maximum(confidence, np.finfo(float).eps)) / 2
        brier += (p - target) ** 2 / 2
    values = np.hstack([correct, losses, brier])
    samples = bootstrap(frame.DATE, values)
    means = values.mean(axis=0)
    results = []
    for i, j in pairs:
        # McNemar requires binary outcomes. Abstain if the winner depends on orientation.
        binary = (correct[:, i] != 0.5) & (correct[:, j] != 0.5)
        wins = int(np.sum(binary & (correct[:, i] > correct[:, j])))
        losses_count = int(np.sum(binary & (correct[:, i] < correct[:, j])))
        row = {
            "candidate": ids[i], "reference": ids[j],
            "excluded": int((~binary).sum()), "wins": wins, "losses": losses_count, "p": mcnemar(wins, losses_count),
        }
        for index, metric in enumerate(["accuracy", "log_loss", "brier_score"]):
            left = index * len(ids) + i
            right = index * len(ids) + j
            diff = samples[:, left] - samples[:, right]
            row[metric] = means[left] - means[right]
            row[f"{metric}_low"], row[f"{metric}_high"] = np.quantile(diff, [0.025, 0.975])
        results.append(row)
    table = pd.DataFrame(results)
    table["holm_p"] = holm(table["p"])
    return table


def generalization(report):
    """Average training and validation scores over the same seven annual folds."""
    rows = []
    for trial in report["experiments"]:
        folds = pd.DataFrame(trial["yearly"])
        row = {"id": trial["id"], "name": trial["name"]}
        for key in METRICS:
            row[f"train_{key}"] = folds[f"train_{key}"].mean()
            row[f"valid_{key}"] = folds[key].mean()
            row[f"gap_{key}"] = folds[f"gap_{key}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    report = json.loads((OUTPUT / "results.json").read_text())
    frame = pd.read_csv(OUTPUT / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")
    check_predictions(frame, report)
    with threadpool_limits(limits=1):
        tests = comparisons(frame)
    tests.to_csv(OUTPUT / "comparisons.csv", index=False)
    generalization(report).to_csv(OUTPUT / "generalization.csv", index=False)
    print(len(frame), "bouts on", frame.DATE.nunique(), "dates.")
    print(len(tests), "paired comparisons.", int((tests.holm_p < 0.05).sum()), "pass Holm at 5%.")


if __name__ == "__main__":
    main()
