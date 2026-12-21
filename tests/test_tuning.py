import json
import unittest

import numpy as np
import pandas as pd

from training.diagnostics import check_predictions
from training.tuning import GRID, OUTPUT, REFERENCE, YEARS, select, tune
from training.walk_forward import VALIDATION_YEARS


class SelectionTests(unittest.TestCase):
    def test_weights_each_fight_and_ignores_current_and_future_scores(self):
        def candidate(losses):
            folds = []
            for year, size, loss in zip(YEARS, (10, 90, 100, 200), losses):
                folds.append({"year": year, "validation_fights": size, "log_loss": loss})
            return folds, None

        options = [candidate([0.2, 0.8, 0, 0]), candidate([0.9, 0.6, 1, 1])]
        index, score = select(options, 2018)
        self.assertEqual(index, 1)
        self.assertAlmostEqual(score, 0.63)
        self.assertEqual(select(options * 2, 2017)[0], 0)

    def test_missing_year_fails(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            select([([], None)], 2019)

    def test_holdout_rejected_before_loading_artifacts(self):
        for a, b in [(2026, 2025), (2025, 2026)]:
            fights = pd.DataFrame({"DATE": [pd.Timestamp(a, 1, 1)]})
            history = pd.DataFrame({"as_of_date": [pd.Timestamp(b, 1, 1)]})
            with self.assertRaisesRegex(ValueError, "Holdout"):
                tune(fights, history)


@unittest.skipUnless(OUTPUT.exists(), "Run training.tuning first")
class TuningReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((OUTPUT / "results.json").read_text())
        cls.search = pd.read_csv(OUTPUT / "search.csv")
        cls.choices = pd.read_csv(OUTPUT / "choices.csv")

    def test_reconstruct_all_choices_from_earlier_losses(self):
        self.assertEqual(len(self.choices), 56)
        self.assertEqual(len(self.search), 330)
        self.assertEqual(self.search.year.max(), 2025)
        for trial in self.report["experiments"][1:]:
            table = self.search[self.search.id == trial["id"]]
            choices = self.choices[self.choices.id == trial["id"]]
            self.assertEqual(choices.year.tolist(), [*VALIDATION_YEARS, 2026])
            self.assertEqual(table.option.nunique(), len(GRID[trial["model"]]))
            for choice in choices.itertuples():
                prior = table[table.year < choice.year]
                scores = {}
                for option, rows in prior.groupby("option"):
                    self.assertEqual(rows.year.tolist(), list(range(2016, choice.year)))
                    scores[option] = np.average(rows.log_loss, weights=rows.validation_fights)
                self.assertEqual(choice.option, min(scores, key=scores.get))
                self.assertAlmostEqual(choice.prior_log_loss, min(scores.values()))
            for fold in trial["yearly"]:
                year = fold["year"]
                option = choices.loc[choices.year == year, "option"].item()
                actual = table[(table.year == year) & (table.option == option)].iloc[0]
                for metric in ("log_loss", "accuracy", "train_accuracy", "gap_accuracy"):
                    self.assertAlmostEqual(actual[metric], fold[metric])

    def test_prediction_coverage_parity_and_pooled_scores(self):
        def read(folder):
            return pd.read_csv(folder / "predictions.csv", parse_dates=["DATE"], float_precision="round_trip")

        frame = read(OUTPUT)
        pd.testing.assert_frame_equal(frame.iloc[:, :5], read(REFERENCE).iloc[:, :5])
        check_predictions(frame, self.report)
        self.assertEqual(len(frame), 3485)
        self.assertEqual(len(self.report["experiments"]), 8)
        for trial in self.report["experiments"]:
            probability = frame[trial["id"]].to_numpy()
            truth = frame.TARGET.to_numpy()
            confidence = np.where(truth == 1, probability, 1 - probability)
            self.assertAlmostEqual(-np.log(confidence).mean(), trial["log_loss"])
            self.assertAlmostEqual(np.mean((truth - probability) ** 2), trial["brier_score"])
            scores = []
            for suffix, labels in [("", truth), ("_reverse", 1 - truth)]:
                scores.append((frame[trial["id"] + suffix] >= 0.5) == labels)
            self.assertAlmostEqual(np.mean(scores), trial["accuracy"])
