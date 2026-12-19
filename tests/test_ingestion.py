"""Run with unittest discovery from the project root."""
import json
import tempfile
from pathlib import Path
import unittest

import pandas as pd
from sqlalchemy import func, select, update

from database.models import Bout, BoutFighter, Event, Fighter, ImportErrorRecord, ImportRun, RoundStats
from ingestion.cleaning import clean_events, clean_fights, load_corrections, read_sources
from ingestion.round_stats import parse_pair, parse_round, seconds
from ingestion.run import run_import
from model_config import PROJECT_ROOT
from inspect_data import prepare_data

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


class CleaningTests(unittest.TestCase):
    def test_event_correction_is_not_applied_twice(self):
        events = pd.read_csv(PROJECT_ROOT / "data" / "ufc_event_details.csv")
        corrected = clean_events(events)
        pd.testing.assert_frame_equal(clean_events(corrected), corrected)

    def test_overlapping_weight_classes_are_rejected(self):
        rules = [
            {"name": "Example", "weight_classes": ["Flyweight Bout"]},
            {"name": "Example", "weight_classes": ["Flyweight Bout", "Bantamweight Bout"]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            path.write_text(json.dumps({"weight_class_identities": rules}))
            with self.assertRaisesRegex(ValueError, "Overlapping identity"):
                load_corrections(path)

    def test_clocks_and_pairs(self):
        self.assertEqual(seconds("1:58"), 118)
        self.assertIsNone(seconds("--"))
        self.assertEqual(parse_pair("7 of 10"), (7, 10))
        self.assertEqual(parse_pair("--"), (None, None))
        with self.assertRaises(ValueError):
            seconds("2:60")
        with self.assertRaises(ValueError):
            parse_pair("10 of 7")
        with self.assertRaises(ValueError):
            parse_round({"ROUND": "Round 1", "CTRL": "--", "KD": "1.5"})

    def test_roster_and_exclusions(self):
        data = read_sources(PROJECT_ROOT / "data")
        self.assertEqual(len(data["fighters"]), 4614)
        self.assertEqual(len(data["profiles"]), 2743)
        self.assertEqual(len(data["events"]), 787)
        self.assertEqual(len(data["fights"]), 8860)
        missing = data["appearances"].loc[
            ~data["appearances"]["FIGHTER_KEY"].isin(data["profiles"]["FIGHTER_KEY"])
        ]
        self.assertEqual(missing["FIGHTER_KEY"].nunique(), 6)
        self.assertEqual(missing["FIGHT_URL"].nunique(), 7)

    def test_conflicting_duplicate(self):
        events = pd.DataFrame([{"EVENT": "Test", "DATE": "2026-01-01", "LOCATION": "X"}])
        fights = pd.DataFrame([
            {"URL": "same", "EVENT": "Test", "OUTCOME": "W/L"},
            {"URL": "same", "EVENT": "Test", "OUTCOME": "L/W"},
        ])
        with self.assertRaisesRegex(ValueError, "Conflicting results"):
            clean_fights(fights, events)


class ImportTests(TemporaryDatabase):
    def test_full_import_repeat_and_correction(self):
        first = run_import(self.engine)
        expected = {Fighter: 4614, Event: 787, Bout: 8853, BoutFighter: 17706, RoundStats: 41572}
        self.assertEqual(first["rows_inserted"], sum(expected.values()))
        self.assertEqual(first["rows_rejected"], 93)

        with self.engine.begin() as connection:
            for model, size in expected.items():
                self.assertEqual(connection.scalar(select(func.count()).select_from(model)), size)

            errors = connection.scalar(select(func.count()).select_from(ImportErrorRecord).where(
                ImportErrorRecord.import_run_id == first["run_id"]
            ))
            self.assertEqual(errors, 93)
            self.check_participants(connection)

            unpaired = (
                select(RoundStats.bout_id, RoundStats.round_number)
                .group_by(RoundStats.bout_id, RoundStats.round_number)
                .having(func.count() != 2)
            )
            self.assertEqual(connection.execute(unpaired).all(), [])
            row = connection.execute(
                select(RoundStats.sig_strikes_landed, RoundStats.sig_strikes_attempted,
                       RoundStats.control_seconds, BoutFighter.result)
                .select_from(RoundStats)
                .join(BoutFighter).join(Fighter).join(Bout, Bout.id == BoutFighter.bout_id)
                .where(Bout.ufcstats_id == "228fefc6923c40a5", Fighter.name == "Umar Nurmagomedov",
                       RoundStats.round_number == 1)
            ).one()
            self.assertEqual(tuple(row), (7, 10, 118, "LOSS"))

        repeated = run_import(self.engine)
        self.assertEqual(repeated["rows_inserted"], 0)
        self.assertEqual(repeated["rows_updated"], 0)
        self.assertEqual(repeated["rows_rejected"], first["rows_rejected"])

        with self.engine.begin() as connection:
            connection.execute(update(Fighter).where(Fighter.ufcstats_id == "93fe7332d16c6ad9").values(name="Test"))

        corrected = run_import(self.engine)
        self.assertEqual(corrected["rows_updated"], 1)
        self.assertEqual(corrected["rows_inserted"], 0)

    def check_participants(self, connection):
        results = {"W": "WIN", "L": "LOSS", "D": "DRAW", "NC": "NO_CONTEST"}
        fights = prepare_data()["fights"].dropna(subset=["A_PROFILE_URL", "B_PROFILE_URL"])
        expected = {}
        for fight in fights.itertuples():
            outcome_a, outcome_b = fight.OUTCOME.split("/")
            day = fight.DATE.date()
            expected[fight.URL, "A"] = (fight.A_PROFILE_URL, results[outcome_a], day)
            expected[fight.URL, "B"] = (fight.B_PROFILE_URL, results[outcome_b], day)

        query = (
            select(Bout.fight_url, BoutFighter.side, Fighter.profile_url, BoutFighter.result, Event.event_date)
            .select_from(BoutFighter).join(Fighter).join(Bout).join(Event)
        )
        actual = {}
        for url, side, profile, result, day in connection.execute(query):
            actual[url, side] = (profile, result, day)

        self.assertEqual(expected, actual)

    def test_failed_import_rolls_back_and_logs_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for filename in ["ufc_event_details.csv", "ufc_fighter_tott.csv", "ufc_fight_results.csv"]:
                (directory / filename).symlink_to(PROJECT_ROOT / "data" / filename)

            with self.engine.connect() as connection:
                before = connection.scalar(select(func.count()).select_from(Bout))

            with self.assertRaises(FileNotFoundError):
                run_import(self.engine, directory)

            with self.engine.connect() as connection:
                self.assertEqual(connection.scalar(select(func.count()).select_from(Bout)), before)
                status, message = connection.execute(
                    select(ImportRun.status, ImportErrorRecord.error_message)
                    .join(ImportErrorRecord).order_by(ImportRun.id.desc()).limit(1)
                ).one()
                self.assertEqual(status, "FAILED")
                self.assertIn("ufc_fight_stats.csv", message)
