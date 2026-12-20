from datetime import date
import unittest

import pandas as pd
from sqlalchemy import insert, select

from database.models import FeatureSnapshot, Fighter
from training.performance import (
    CONTROL, GRAPPLING, KEYS, STRIKING, TOTALS, build_performance_history, performance_rates,
)

if __package__:
    from .test_database import TemporaryDatabase
    from .test_expanded_schema import expanded
else:
    from test_database import TemporaryDatabase
    from test_expanded_schema import expanded


def appearance(bout_id, day, fighter_id=1, seconds=300, **changes):
    row = dict.fromkeys(STRIKING + GRAPPLING + CONTROL, 0)
    row.update(
        fighter_id=fighter_id, bout_id=bout_id, event_date=pd.Timestamp(day),
        fight_seconds=seconds, stats_seconds=seconds, control_measured_seconds=seconds,
    )
    row.update(changes)
    return row


class PerformanceTests(unittest.TestCase):
    def test_same_day_isolation_and_order(self):
        data = pd.DataFrame([
            appearance(1, "2020-02-01", knockdowns=10),
            appearance(2, "2020-01-01", knockdowns=2),
            appearance(3, "2020-01-01", knockdowns=3),
            appearance(4, "2020-01-02", fighter_id=2, knockdowns=100),
        ])
        history = build_performance_history(data)
        self.assertEqual(history["fighter_id"].tolist(), [1, 1, 2])
        self.assertEqual(history["prior_appearances"].tolist(), [0, 2, 0])
        self.assertEqual(history["knockdowns"].tolist(), [0, 5, 0])

        data.loc[0, "knockdowns"] = 9
        pd.testing.assert_frame_equal(history, build_performance_history(data.iloc[::-1]))

    def test_cutoff_excludes_current_and_future_fighters(self):
        data = pd.DataFrame([
            appearance(1, "2020-01-01", reversals=1),
            appearance(2, "2020-02-01", reversals=4),
            appearance(3, "2020-02-02", fighter_id=2),
        ])
        history = build_performance_history(data, as_of="2020-02-01")
        self.assertEqual(history["reversals"].tolist(), [0, 1])
        self.assertTrue(build_performance_history(data, as_of="2020-01-01").empty)

    def test_totals_are_weighted_by_time_and_attempts(self):
        data = pd.DataFrame([
            appearance(1, "2020-01-01", seconds=60, sig_strikes_landed=2, sig_strikes_attempted=2),
            appearance(2, "2020-02-01", seconds=240, sig_strikes_landed=8, sig_strikes_attempted=18),
        ])
        history = build_performance_history(data, as_of="2020-03-01")
        rates = performance_rates(history)
        self.assertTrue(rates.drop(columns=KEYS).iloc[0].isna().all())
        self.assertEqual(rates.iloc[-1]["sig_strike_accuracy"], 0.5)
        self.assertEqual(rates.iloc[-1]["sig_strikes_landed_per_min"], 2)
        self.assertEqual(rates.iloc[-1]["takedowns_per_15"], 0)
        self.assertTrue(pd.isna(rates.iloc[-1]["takedown_accuracy"]))

    def test_missing_statistics_and_control_use_separate_exposures(self):
        missing = dict.fromkeys(STRIKING + GRAPPLING + CONTROL, None)
        data = pd.DataFrame([
            appearance(1, "2020-01-01", stats_seconds=0, control_measured_seconds=0, **missing),
            appearance(2, "2020-02-01", control_measured_seconds=0,
                       control_seconds=None, opponent_control_seconds=None, submission_attempts=1),
            appearance(3, "2020-03-01", seconds=150, control_seconds=30, opponent_control_seconds=60),
        ])
        history = build_performance_history(data, as_of="2020-04-01")
        rates = performance_rates(history)
        self.assertTrue(pd.isna(rates.iloc[1]["submission_attempts_per_15"]))
        self.assertTrue(pd.isna(rates.iloc[2]["control_fraction"]))
        self.assertEqual(history.iloc[-1]["fight_seconds"], 750)
        self.assertEqual(history.iloc[-1]["stats_seconds"], 450)
        self.assertEqual(rates.iloc[-1]["submission_attempts_per_15"], 2)
        self.assertEqual(rates.iloc[-1]["control_fraction"], 0.2)
        self.assertEqual(rates.iloc[-1]["control_differential"], -0.2)

    def test_inconsistent_measurements_are_rejected(self):
        row = appearance(1, "2020-01-01")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_performance_history(pd.DataFrame([row, row]))
        for changes in [
            {"control_seconds": None}, {"stats_seconds": 301}, {"control_measured_seconds": -1},
            {"stats_seconds": 0, "control_measured_seconds": 0, "knockdowns": 1},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                build_performance_history(pd.DataFrame([{**row, **changes}]))


class GeneratedRateTests(TemporaryDatabase):
    def test_all_rates_match_postgresql(self):
        table = FeatureSnapshot.__table__
        with self.engine.begin() as connection:
            fighter_id = connection.scalar(
                insert(Fighter).values(name="Test", provisional_key="test").returning(Fighter.id)
            )
            bout = appearance(
                1, "2024-12-31", fighter_id, seconds=420,
                sig_strikes_landed=30, sig_strikes_attempted=55,
                sig_strikes_absorbed=36, sig_strikes_faced=69,
                head_landed=14, head_attempted=20, knockdowns=1, knockdowns_suffered=2,
                takedowns_landed=2, takedowns_attempted=5, takedowns_conceded=1,
                takedowns_faced=4, control_seconds=54, opponent_control_seconds=120,
                submission_attempts=3, reversals=1,
            )
            history = build_performance_history(pd.DataFrame([bout]), as_of="2025-01-01")
            preview = performance_rates(history).drop(columns=KEYS)
            self.assertEqual(len(preview.columns), 17)

            for index, totals in enumerate(history[TOTALS].to_dict("records")):
                record = expanded(fighter_id)
                record.update(totals)
                record["as_of_date"] = history.iloc[index]["as_of_date"].date()
                record["data_through"] = record["as_of_date"] - pd.Timedelta(days=1)
                if index:
                    record.update(last_fight_date=date(2024, 12, 31), days_since_last_fight=1)

                connection.execute(insert(table), record)
                query = select(table).where(table.c.as_of_date == record["as_of_date"])
                actual = connection.execute(query).mappings().one()
                for name, value in preview.iloc[index].items():
                    if pd.isna(value):
                        self.assertIsNone(actual[name])
                    else:
                        self.assertAlmostEqual(value, actual[name], places=12, msg=name)
