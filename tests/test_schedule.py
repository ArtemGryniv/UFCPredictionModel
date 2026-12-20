import plistlib
import unittest
from unittest.mock import patch

from ingestion.schedule import job
from ingestion.weekly import main


class ScheduleTests(unittest.TestCase):
    @patch("ingestion.schedule.shutil.which", return_value="/usr/local/bin/docker")
    def test_calendar_and_entry_point(self, _):
        config = plistlib.loads(plistlib.dumps(job()))
        self.assertEqual(config["StartCalendarInterval"], {"Weekday": 6, "Hour": 23, "Minute": 55})
        self.assertEqual(config["ProgramArguments"][1:], ["-m", "ingestion.weekly"])
        self.assertNotIn("RunAtLoad", config)
        self.assertNotIn("POSTGRES_PASSWORD", config["EnvironmentVariables"])

    @patch("ingestion.weekly.update_from_github")
    @patch("ingestion.weekly.get_engine")
    @patch("ingestion.weekly.subprocess.run")
    def test_database_before_update(self, run, engine, update):
        with patch("builtins.print"):
            main()
        self.assertEqual(run.call_args.args[0], ["docker", "compose", "up", "-d", "--wait", "db"])
        update.assert_called_once_with(engine.return_value)
