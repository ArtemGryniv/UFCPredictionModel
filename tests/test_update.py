import shutil
from unittest.mock import patch

from sqlalchemy import select, func

from database.models import EXPANDED_VERSION, FeatureSnapshot, ImportRun, Fighter
from features import FEATURE_VERSION
from ingestion.github import FILES
from ingestion.run import run_import
from ingestion.update import update_from_github
from model_config import PROJECT_ROOT

if __package__:
    from .test_database import TemporaryDatabase
else:
    from test_database import TemporaryDatabase


class UpdateTests(TemporaryDatabase):
    def test_transaction_and_checkpoint(self):
        run_import(self.engine)
        source = PROJECT_ROOT / "data"

        def copy_files(sha, directory):
            for name in FILES:
                shutil.copyfile(source / name, directory / name)

        with patch("ingestion.update.latest_commit", return_value="a" * 40), patch(
            "ingestion.update.download", side_effect=copy_files
        ) as download:
            with patch("ingestion.update.build_catalog_from_db", side_effect=ValueError("Bad catalog")):
                with self.assertRaisesRegex(ValueError, "Bad catalog"):
                    update_from_github(self.engine)

            with self.engine.connect() as connection:
                self.assertEqual(connection.scalar(select(func.count()).select_from(FeatureSnapshot)), 0)
                self.assertEqual(connection.scalar(select(ImportRun.status).order_by(ImportRun.id.desc())), "FAILED")

            report = update_from_github(self.engine)
            self.assertEqual(report["status"], "updated")
            self.assertEqual(report["snapshots"]["latest"], 2743)
            self.assertEqual(report["expanded_snapshots"], report["snapshots"])
            self.assertEqual(report["expanded_snapshots"]["rows_inserted"], 20360)
            self.assertEqual(update_from_github(self.engine)["status"], "unchanged")
            self.assertEqual(download.call_count, 2)

            repeated = update_from_github(self.engine, force=True)
            for version in ("snapshots", "expanded_snapshots"):
                self.assertEqual(repeated[version]["rows_inserted"], 0)
                self.assertEqual(repeated[version]["rows_updated"], 0)

            def truncate_after_complete_line(sha, directory):
                copy_files(sha, directory)
                path = directory / "ufc_fighter_tott.csv"
                lines = path.read_bytes().splitlines(keepends=True)
                path.write_bytes(b"".join(lines[:-1]))

            download.side_effect = truncate_after_complete_line
            with self.assertRaisesRegex(ValueError, "omit existing fighters"):
                update_from_github(self.engine, force=True)

            with self.engine.connect() as connection:
                self.assertEqual(connection.scalar(select(func.count()).select_from(Fighter)), 4614)
                version = FeatureSnapshot.feature_version
                totals = connection.execute(select(version, func.count()).group_by(version))
                self.assertEqual(dict(totals.all()), {FEATURE_VERSION: 20360, EXPANDED_VERSION: 20360})
            self.assertEqual(update_from_github(self.engine)["status"], "unchanged")
