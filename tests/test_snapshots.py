"""Chronology, persistence and parity checks for PostgreSQL snapshots."""
import json
import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import func, select, update

from database.models import FeatureSnapshot, Fighter
from features import FEATURE_VERSION
from fighters import SNAPSHOT_PATH, build_snapshots, matchup_features
from ingestion.run import run_import
from inspect_data import add_history, prepare_data, training_rows
from model_config import FEATURE_COLUMNS
from predict import load_model, predict_matchup
from snapshots.generate import generate_snapshots
from snapshots.load import save_snapshots
from snapshots.run import run_snapshots

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.profiles = pd.DataFrame({
            "FIGHTER_KEY": [1, 2],
            "FIGHTER": ["Same Name", "Same Name"],
            "DOB": [pd.Timestamp("1990-01-01"), pd.NaT],
            "HEIGHT_IN": [71, None],
            "REACH_IN": [74, None],
        })
        self.appearances = pd.DataFrame({
            "FIGHTER_KEY": [1, 1, 1, 2],
            "DATE": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-08", "2020-01-08"]),
            "WIN": [1, 0, 0, 0],
            "DECISIVE": [1, 1, 0, 0],
        })

    def test_same_day_inactivity_and_missing_values(self):
        historical, latest = generate_snapshots(self.profiles, self.appearances)
        self.assertEqual(len(historical), 3)
        first, second, debut = historical
        self.assertEqual(first["prior_fights"], 0)
        self.assertIsNone(first["prior_win_rate"])
        self.assertEqual(second["prior_win_rate"], 0.5)
        self.assertEqual(second["days_since_last_fight"], 7)
        self.assertEqual(latest[0]["prior_fights"], 2)
        self.assertEqual(latest[0]["days_since_last_fight"], 1)
        self.assertEqual(latest[0]["as_of_date"], date(2020, 1, 9))
        self.assertFalse(latest[1]["prediction_eligible"])
        self.assertIsNone(debut["age_years"])
        self.assertIn("missing_reach_inches", debut["data_quality_flags"])

    def test_future_and_same_day_results_do_not_leak(self):
        original, _ = generate_snapshots(self.profiles, self.appearances)
        self.appearances.loc[2, ["WIN", "DECISIVE"]] = 1
        changed, _ = generate_snapshots(self.profiles, self.appearances)
        self.assertEqual(original, changed)

    def test_empty_history(self):
        with self.assertRaisesRegex(ValueError, "No bouts"):
            generate_snapshots(self.profiles, self.appearances.iloc[:0])


class DatabaseSnapshotTests(TemporaryDatabase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        run_import(cls.engine)
        cls.report = run_snapshots(cls.engine)
        cls.reference = json.loads(SNAPSHOT_PATH.read_text())
        cls.labels = {row["profile_url"]: row["label"] for row in cls.reference["fighters"]}
        cls.prepared = prepare_data()

        with cls.engine.connect() as connection:
            query = select(FeatureSnapshot.__table__, Fighter.profile_url).join(Fighter)
            cls.rows = {}
            for row in connection.execute(query).mappings():
                label = cls.labels[row["profile_url"]]
                cls.rows[label, row["as_of_date"]] = row

    def test_training_pipeline_parity(self):
        if __package__:
            from .test_training import verify_baseline
        else:
            from test_training import verify_baseline

        with self.engine.connect() as connection:
            verify_baseline(connection)

    def test_counts_and_repeated_generation(self):
        self.assertEqual(self.report["historical"], 17617)
        self.assertEqual(self.report["latest"], 2743)
        self.assertEqual(self.report["rows_inserted"], 20360)
        self.assertEqual(len(self.rows), 20360)
        self.assertEqual(self.report["as_of"], self.reference["feature_as_of"])
        with patch("pandas.read_csv", side_effect=AssertionError("Unexpected CSV read")):
            repeated = run_snapshots(self.engine)
        self.assertEqual(repeated["rows_inserted"], 0)
        self.assertEqual(repeated["rows_updated"], 0)

    def test_latest_json_and_excluded_bouts(self):
        cutoff = date.fromisoformat(self.report["as_of"])
        appearances = self.prepared["appearances"]
        unknown = ~appearances["FIGHTER_KEY"].isin(self.labels.values())
        omitted = appearances.loc[unknown, "FIGHT_URL"]
        excluded = appearances["FIGHT_URL"].isin(omitted)
        affected = set(appearances.loc[excluded & ~unknown, "FIGHTER_KEY"])
        self.assertEqual(len(affected), 7)

        filtered = build_snapshots(
            self.prepared["profiles"], appearances.loc[~excluded], as_of=cutoff
        )
        originals = {f["label"]: f for f in self.reference["fighters"]}
        changed = set()
        for fighter in filtered["fighters"]:
            key = fighter["label"]
            row = self.rows[key, cutoff]
            stats = {field: row[field] for field in fighter["stats"]}
            self.assertEqual(stats, fighter["stats"])
            self.assertEqual(row["prediction_eligible"], fighter["prediction_eligible"])
            self.assertEqual(row["data_quality_flags"], fighter["data_quality_flags"])
            previous = row["last_fight_date"]
            self.assertEqual(previous.isoformat() if previous else None, fighter["last_fight_date"])
            if stats != originals[key]["stats"]:
                changed.add(key)

        self.assertEqual(changed, affected)
        pair = ["Jon Jones", "Daniel Cormier"]
        database = []
        for key in pair:
            row = self.rows[key, cutoff]
            database.append({"stats": row})

        model = load_model()
        expected = matchup_features(originals[pair[0]], originals[pair[1]])
        actual = matchup_features(*database)
        self.assertEqual(expected, actual)
        self.assertEqual(predict_matchup(expected, model=model), predict_matchup(actual, model=model))

    def test_historical_training_features(self):
        data = self.prepared["model_data"]
        known = set(self.labels.values())
        included = data["FIGHTER_A_KEY"].isin(known) & data["FIGHTER_B_KEY"].isin(known)
        self.assertEqual(included.sum(), 8698)
        missing_dates = {}
        for bout in data.loc[~included].itertuples():
            for key in [bout.FIGHTER_A_KEY, bout.FIGHTER_B_KEY]:
                if key in known:
                    missing_dates[key] = bout.DATE.date()

        fights = self.prepared["fights"].dropna(subset=["A_PROFILE_URL", "B_PROFILE_URL"])
        appearances = self.prepared["appearances"]
        retained = appearances.loc[appearances["FIGHT_URL"].isin(fights["URL"])]
        filtered = training_rows(add_history(fights, retained)).set_index("URL")

        actual = []
        expected = []
        for bout in data.loc[included].itertuples():
            day = bout.DATE.date()
            keys = [bout.FIGHTER_A_KEY, bout.FIGHTER_B_KEY]
            a, b = [self.rows[key, day] for key in keys]
            for key, row in zip(keys, [a, b]):
                self.assertLess(row["data_through"], day)
                self.assertEqual(row["feature_version"], FEATURE_VERSION)
                if key in missing_dates and missing_dates[key] < day:
                    side = "A" if key == keys[0] else "B"
                    self.assertEqual(row["prior_fights"], getattr(bout, side + "_PRIOR_UFC_FIGHTS") - 1)

            values = matchup_features({"stats": a}, {"stats": b})
            actual.append([values[k] for k in FEATURE_COLUMNS])
            if any(key in missing_dates and missing_dates[key] < day for key in keys):
                expected.append(filtered.loc[bout.URL, list(FEATURE_COLUMNS)].to_numpy(dtype=float))
            else:
                expected.append([getattr(bout, k) for k in FEATURE_COLUMNS])

        np.testing.assert_allclose(np.array(actual, dtype=float), expected, rtol=0, atol=1e-12)

    def test_rollback_and_repair(self):
        row = next(iter(self.rows.values()))
        target = update(FeatureSnapshot).where(
            FeatureSnapshot.fighter_id == row["fighter_id"],
            FeatureSnapshot.as_of_date == row["as_of_date"],
        )
        with self.engine.begin() as connection:
            connection.execute(target.values(height_inches=999))

        def fail_after_write(*args):
            save_snapshots(*args)
            raise RuntimeError("Forced rollback")

        with patch("snapshots.run.save_snapshots", side_effect=fail_after_write):
            with self.assertRaisesRegex(RuntimeError, "Forced rollback"):
                run_snapshots(self.engine)

        with self.engine.connect() as connection:
            count = select(func.count()).select_from(FeatureSnapshot).where(FeatureSnapshot.height_inches == 999)
            self.assertEqual(connection.scalar(count), 1)

        self.assertEqual(run_snapshots(self.engine)["rows_updated"], 1)
