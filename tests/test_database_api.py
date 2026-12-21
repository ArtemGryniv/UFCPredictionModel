"""Exercise the default serving path against a disposable PostgreSQL database."""
import unittest
from datetime import date
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import event, select, update
from sqlalchemy.exc import OperationalError

from api import API_PREFIX, create_app
from database.models import FeatureSnapshot, Fighter
from fighters import FighterPredictor
from model_config import MODEL_PATH
from ingestion.run import run_import
from snapshots.run import run_snapshots

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


class StartupTests(unittest.TestCase):
    def test_unavailable_database_does_not_fall_back_to_json(self):
        error = OperationalError("connect", {}, Exception("offline"))
        with patch("api.get_engine", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "Unable to load PostgreSQL"):
                with TestClient(create_app()):
                    pass


class LegacyDatabaseApiTests(TemporaryDatabase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        run_import(cls.engine)
        run_snapshots(cls.engine)
        cls.offline = FighterPredictor()

    def setUp(self):
        self.enterContext(patch("api.get_engine", return_value=self.engine))

    def test_catalog_and_requests_use_one_query(self):
        queries = []

        def record_query(*args):
            queries.append(args[2])

        event.listen(self.engine, "before_cursor_execute", record_query)
        self.addCleanup(event.remove, self.engine, "before_cursor_execute", record_query)

        app = create_app(model_path=MODEL_PATH)
        with patch("pandas.read_csv", side_effect=AssertionError("Unexpected CSV read")), TestClient(app) as client:
            self.assertEqual(len(queries), 1)
            cached = app.state.predictor.fighters
            self.assertEqual(cached.keys(), self.offline.fighters.keys())
            changed = set()
            for fighter_id, fighter in cached.items():
                original = self.offline.fighters[fighter_id]
                for field in ["name", "label", "aliases", "profile_url"]:
                    self.assertEqual(fighter[field], original[field])
                if original != fighter:
                    changed.add(fighter["name"])

            self.assertEqual(changed, {
                "Ding Meng", "Davey Grant", "Dustin Jacoby", "Ernesta Kareckaite",
                "Rizvan Kuniev", "Wes Schultz", "Marcin Tybura",
            })

            items = client.get(API_PREFIX + "/fighters?query=Bruno%20Silva").json()["items"]
            self.assertEqual({item["label"] for item in items}, {"Bruno Silva [FLW]", "Bruno Silva [MW]"})
            a = self.offline.resolve("Jon Jones")["id"]
            b = self.offline.resolve("Daniel Cormier")["id"]
            expected = self.offline.predict(a, b)
            for path in ["/health", "/models/current", "/fighters/" + a]:
                self.assertEqual(client.get(API_PREFIX + path).status_code, 200)

            for _ in range(3):
                response = client.post(API_PREFIX + "/predictions", json={
                    "fighter_a_id": a, "fighter_b_id": b,
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {**expected, "evaluation_url": API_PREFIX + "/models/current"})

            self.assertEqual(len(queries), 1)
        self.assertIsNone(app.state.predictor)

    def test_refresh_and_incomplete_batch(self):
        fighter = self.offline.resolve("Jon Jones")
        fighter_id = fighter["id"]
        path = API_PREFIX + "/fighters/" + fighter_id
        original = fighter["stats"]["height_inches"]
        target = update(FeatureSnapshot).where(
            FeatureSnapshot.fighter_id == select(Fighter.id).where(Fighter.ufcstats_id == fighter_id).scalar_subquery(),
            FeatureSnapshot.as_of_date == date.fromisoformat(self.offline.catalog["feature_as_of"]),
        )
        app = create_app(model_path=MODEL_PATH)
        try:
            with TestClient(app) as client:
                with self.engine.begin() as connection:
                    connection.execute(target.values(height_inches=original + 1))
                self.assertEqual(client.get(path).json()["fighter"]["stats"]["height_inches"], original)

            with TestClient(app) as client:
                self.assertEqual(client.get(path).json()["fighter"]["stats"]["height_inches"], original + 1)

            with self.engine.begin() as connection:
                connection.execute(target.values(feature_version="different-version"))

            with self.assertRaisesRegex(RuntimeError, "Missing or incomplete"):
                with TestClient(app):
                    pass
        finally:
            run_snapshots(self.engine)

    def test_background_refresh_reuses_model(self):
        import time
        from sqlalchemy import insert
        from database.models import ImportRun

        fighter_id = self.offline.resolve("Jon Jones")["id"]
        target = update(FeatureSnapshot).where(
            FeatureSnapshot.fighter_id == select(Fighter.id).where(Fighter.ufcstats_id == fighter_id).scalar_subquery(),
            FeatureSnapshot.as_of_date == date.fromisoformat(self.offline.catalog["feature_as_of"]),
        )
        app = create_app(model_path=MODEL_PATH, refresh_seconds=0.1)
        try:
            with TestClient(app) as client:
                old = app.state.predictor
                with self.engine.begin() as connection:
                    connection.execute(target.values(height_inches=77))
                    connection.execute(insert(ImportRun).values(
                        status="COMPLETED", source_hashes={"github_commit": "b" * 40},
                    ))

                deadline = time.monotonic() + 8
                while app.state.predictor is old and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertIsNot(old, app.state.predictor)
                self.assertIs(old.model, app.state.predictor.model)
                result = client.get(API_PREFIX + "/fighters/" + fighter_id).json()
                self.assertEqual(result["fighter"]["stats"]["height_inches"], 77)
        finally:
            run_snapshots(self.engine)
