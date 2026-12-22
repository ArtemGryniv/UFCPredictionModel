import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.github import FILES, download, latest_commit


class DownloadTests(unittest.TestCase):
    @patch("ingestion.github.fetch")
    def test_pinned_download(self, fetch):
        sha = "a" * 40
        fetch.return_value = (sha + "\n").encode()
        self.assertEqual(latest_commit(), sha)

        def write_csv(url, option, path):
            self.assertTrue(url.endswith(f"/{sha}/{Path(path).name}"))
            Path(path).write_text("header\nrecord\n")

        fetch.side_effect = write_csv
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            download(sha, directory)
            self.assertEqual(set(FILES), {path.name for path in directory.iterdir()})
            with self.assertRaises(ValueError):
                download(sha, directory)

    @patch("ingestion.github.fetch", return_value=b"error")
    def test_invalid_response(self, fetch):
        with self.assertRaises(ValueError):
            latest_commit()


class ExportTests(unittest.TestCase):
    def test_rejects_fighter_url_in_event_export(self):
        from ingestion.validate import HEADERS, validate_export

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "ufc_event_details.csv"
            path.write_text(HEADERS[path.name] + "\nEvent,http://ufcstats.com/fighter-details/0123456789abcdef,2026-01-01,City")
            with self.assertRaisesRegex(ValueError, "Invalid URL in ufc_event_details.csv"):
                validate_export(directory)

    def test_rejects_changed_schema_and_truncated_data(self):
        from ingestion.validate import HEADERS, validate_export

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / FILES[0]
            for contents in ["bad,header", HEADERS[path.name], HEADERS[path.name] + "\npartial,row"]:
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    validate_export(directory)
