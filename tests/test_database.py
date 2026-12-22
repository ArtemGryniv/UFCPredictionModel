"""Opt-in integration tests against a disposable database in local PostgreSQL."""
import os
import unittest
from datetime import date
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from database.connection import database_url
from database.models import Base, Bout, BoutFighter, Event, Fighter, RoundStats


@unittest.skipUnless(os.getenv("RUN_DB_TESTS") == "1", "requires local PostgreSQL")
class TemporaryDatabase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        url = database_url()
        if url.host not in {"127.0.0.1", "localhost", "::1"}:
            raise RuntimeError("Run disposable database tests on local PostgreSQL only.")
        name = "ufc_test_" + uuid4().hex
        admin = create_engine(url, isolation_level="AUTOCOMMIT")
        cls.addClassCleanup(admin.dispose)

        with admin.connect() as connection:
            connection.exec_driver_sql(f"CREATE DATABASE {name}")

        def remove_test_database():
            with admin.connect() as connection:
                connection.exec_driver_sql(f"DROP DATABASE {name}")

        cls.addClassCleanup(remove_test_database)
        cls.engine = create_engine(url.set(database=name))
        cls.addClassCleanup(cls.engine.dispose)

        with cls.engine.begin() as connection:
            config = Config("alembic.ini")
            config.attributes["connection"] = connection
            command.upgrade(config, "head")


class DatabaseTests(TemporaryDatabase):
    def setUp(self):
        self.connection = self.engine.connect()
        self.addCleanup(self.connection.close)
        self.connection.begin()

    def test_migration_round_trip(self):
        config = Config("alembic.ini")
        config.attributes["connection"] = self.connection
        command.downgrade(config, "base")
        self.assertEqual(inspect(self.connection).get_table_names(), ["alembic_version"])

        command.upgrade(config, "head")
        tables = set(inspect(self.connection).get_table_names())
        self.assertEqual(tables, set(Base.metadata.tables) | {"alembic_version"})

    def insert_bout(self, outcome="DECISIVE", results=("WIN", "LOSS")):
        event = Event(name="Test", event_date=date(2025, 1, 1), ufcstats_id="a" * 16, event_url="event")
        bout = Bout(
            event=event, weight_class="Lightweight", outcome_type=outcome,
            ufcstats_id="b" * 16, fight_url="fight",
        )
        for side, result in zip("AB", results):
            fighter = Fighter(name=side, provisional_key=side)
            participant = BoutFighter(fighter=fighter, side=side, result=result)
            participant.rounds.append(RoundStats(round_number=1, head_landed=2, head_attempted=3))
            bout.participants.append(participant)

        with Session(self.connection) as session:
            session.add(bout)
            session.commit()
        self.connection.exec_driver_sql("SET CONSTRAINTS ALL IMMEDIATE")

    def test_decisive(self):
        self.insert_bout()

    def test_draw(self):
        self.insert_bout("DRAW", ("DRAW", "DRAW"))

    def test_no_contest(self):
        self.insert_bout("NO_CONTEST", ("NO_CONTEST", "NO_CONTEST"))

    def test_missing_participant(self):
        with self.assertRaisesRegex(IntegrityError, "needs two results"):
            self.insert_bout(results=("WIN",))

    def test_two_winners(self):
        with self.assertRaisesRegex(IntegrityError, "needs two results"):
            self.insert_bout(results=("WIN", "WIN"))

    def test_invalid_edits(self):
        self.insert_bout()
        cases = [
            ("UPDATE bouts SET outcome_type = 'DRAW'", "23514"),
            ("UPDATE bout_fighters SET side = 'A'", "23505"),
            ("UPDATE round_stats SET head_landed = 4", "23514"),
            ("UPDATE round_stats SET control_seconds = -1", "23514"),
            ("UPDATE round_stats SET fighter_id = -1 WHERE fighter_id = (SELECT min(fighter_id) FROM round_stats)", "23503"),
            ("UPDATE fighters SET provisional_key = NULL", "23514"),
            ("DELETE FROM round_stats", None),
            ("DELETE FROM bout_fighters WHERE side = 'B'", "23514"),
        ]
        for statement, expected_code in cases:
            if expected_code is None:
                self.connection.exec_driver_sql(statement)
                continue

            with self.subTest(statement=statement):
                with self.assertRaises(IntegrityError) as error:
                    with self.connection.begin_nested():
                        self.connection.exec_driver_sql(statement)
                self.assertEqual(error.exception.orig.sqlstate, expected_code)

    def test_snapshot_cutoff(self):
        self.insert_bout()
        self.connection.exec_driver_sql("""
            INSERT INTO feature_snapshots (
                fighter_id, as_of_date, feature_version, data_through,
                prior_fights, prior_wins, prior_losses, prediction_eligible
            )
            SELECT id, DATE '2025-01-01', 'v1', DATE '2024-12-31', 0, 0, 0, false
            FROM fighters
        """)
        with self.assertRaisesRegex(IntegrityError, "past_only"):
            self.connection.exec_driver_sql("UPDATE feature_snapshots SET data_through = as_of_date")

    def test_single_active_model(self):
        self.connection.exec_driver_sql("""
            INSERT INTO model_versions (
                version, algorithm, feature_version, feature_columns, hyperparameters,
                dependency_versions, training_start, training_end, training_fights,
                artifact_path, artifact_sha256, dataset_sha256, is_active
            )
            SELECT version, 'logistic', 'v1', ARRAY['AGE_DIFF'], '{}', '{}',
                   DATE '2020-01-01', DATE '2024-12-31', 10, 'test.joblib',
                   repeat('a', 64), repeat('b', 64), version = 'v1'
            FROM unnest(ARRAY['v1', 'v2']) AS version
        """)
        with self.assertRaisesRegex(IntegrityError, "uq_active_model"):
            self.connection.exec_driver_sql("UPDATE model_versions SET is_active = true")
