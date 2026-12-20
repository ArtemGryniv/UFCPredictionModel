"""Exercise the v2 storage contract in a disposable PostgreSQL database."""
from datetime import date

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import insert, select, update
from sqlalchemy.exc import IntegrityError, ProgrammingError

from database.models import Base, EXPANDED_VERSION, FeatureSnapshot, Fighter
from features import FEATURE_VERSION
from snapshots.load import save_snapshots

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


TABLE = FeatureSnapshot.__table__


def debut(fighter_id):
    return {
        "fighter_id": fighter_id,
        "feature_version": FEATURE_VERSION,
        "as_of_date": date(2025, 1, 1),
        "data_through": date(2024, 12, 31),
        "age_years": 35.0,
        "height_inches": None,
        "reach_inches": None,
        "prior_fights": 0,
        "prior_wins": 0,
        "prior_losses": 0,
        "prior_win_rate": None,
        "last_fight_date": None,
        "days_since_last_fight": None,
        "prediction_eligible": False,
        "data_quality_flags": ["insufficient_history"],
    }


def expanded(fighter_id):
    values = debut(fighter_id)
    for column in TABLE.columns:
        if column.computed is None and column.name != "created_at":
            values.setdefault(column.name, 0)
    values.update(feature_version=EXPANDED_VERSION, elo_rating=1500.0)
    return values


class ExpandedSchemaTests(TemporaryDatabase):
    def setUp(self):
        self.connection = self.engine.connect()
        self.addCleanup(self.connection.close)
        self.connection.begin()
        self.config = Config("alembic.ini")
        self.config.attributes["connection"] = self.connection
        self.fighter_id = self.connection.scalar(
            insert(Fighter).values(name="Example", provisional_key="example").returning(Fighter.id)
        )

    def test_existing_v1_and_migration_parity(self):
        command.downgrade(self.config, "dc9381883b31")
        snapshot = debut(self.fighter_id)
        save_snapshots(self.connection, [snapshot], [])
        command.upgrade(self.config, "head")
        context = MigrationContext.configure(self.connection)
        self.assertEqual(compare_metadata(context, Base.metadata), [])

        current = self.connection.execute(select(TABLE)).mappings().one()
        for key, value in snapshot.items():
            self.assertEqual(current[key], value)
        self.assertIsNone(current["age_squared_centered"])
        self.assertIsNone(current["elo_rating"])

        counts = save_snapshots(self.connection, [expanded(self.fighter_id)], [])
        self.assertEqual(counts["rows_inserted"], 1)
        counts = save_snapshots(self.connection, [snapshot], [])
        self.assertEqual(counts, {"rows_inserted": 0, "rows_updated": 0})
        self.assertEqual(len(self.connection.execute(select(TABLE)).all()), 2)
        with self.assertRaisesRegex(ProgrammingError, "Archive and remove"):
            command.downgrade(self.config, "dc9381883b31")

    def test_debut_and_invalid_inputs(self):
        self.connection.execute(insert(TABLE), expanded(self.fighter_id))
        row = self.connection.execute(select(TABLE)).mappings().one()
        self.assertEqual(row["age_squared_centered"], 25)
        self.assertIsNone(row["sig_strike_accuracy"])
        self.assertIsNone(row["control_fraction"])
        self.assertIsNone(row["last_5_win_rate"])
        self.assertIsNone(row["avg_opponent_elo"])

        for changes in [
            {"elo_rating": None}, {"elo_rating": 1600}, {"elo_rating": float("nan")},
            {"stats_seconds": 2}, {"reversals": -1}, {"sig_strikes_landed": 1},
            {"submission_wins": 1}, {"win_streak": 1}, {"last_3_wins": 1},
            {"feature_version": FEATURE_VERSION}, {"control_seconds": 1},
        ]:
            with self.subTest(changes=changes), self.assertRaises(IntegrityError):
                with self.connection.begin_nested():
                    self.connection.execute(update(TABLE).values(**changes))

    def test_measured_exposure_and_generated_values(self):
        row = expanded(self.fighter_id)
        row.update(
            prior_appearances=3, prior_fights=2, prior_wins=1, prior_losses=1,
            prior_win_rate=0.5, prediction_eligible=True, data_quality_flags=[],
            last_fight_date=date(2024, 12, 1), days_since_last_fight=31,
            fight_seconds=1800, stats_seconds=1200, last_3_stats_seconds=1200,
            sig_strikes_landed=60, sig_strikes_attempted=150,
            sig_strikes_absorbed=80, sig_strikes_faced=200,
            last_3_sig_landed=60, last_3_sig_absorbed=80,
            control_seconds=120, control_measured_seconds=600, opponent_control_seconds=180,
            takedowns_attempted=4, takedowns_landed=0, knockdowns=2,
            ko_wins=1, last_3_wins=1, last_5_wins=1, win_streak=1,
            opponent_elo_sum=3100, rated_opponents=2,
        )
        save_snapshots(self.connection, [row], [])
        current = self.connection.execute(select(TABLE)).mappings().one()
        expected = {
            "octagon_minutes": 30, "avg_fight_seconds": 600, "sig_strikes_landed_per_min": 3,
            "sig_strike_accuracy": 0.4, "sig_strike_defense": 0.6, "sig_strike_differential": -1,
            "last_3_sig_differential": -1, "knockdowns_per_15": 1.5, "control_fraction": 0.2,
            "control_differential": -0.1, "takedown_accuracy": 0, "finish_rate": 0.5,
            "last_5_win_rate": 0.5, "avg_opponent_elo": 1550,
        }
        for field, value in expected.items():
            self.assertAlmostEqual(current[field], value, msg=field)
        self.assertIsNone(current["takedown_defense"])

        row["takedowns_landed"] = 2
        save_snapshots(self.connection, [row], [])
        self.assertEqual(self.connection.scalar(select(TABLE.c.takedown_accuracy)), 0.5)
