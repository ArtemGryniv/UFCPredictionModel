import os
import unittest
from unittest.mock import patch

from database.connection import database_url


class DatabaseSettingsTests(unittest.TestCase):
    @patch("database.connection.dotenv_values", return_value={})
    @patch.dict(os.environ, {"POSTGRES_USER": "reader", "POSTGRES_DB": "test",
                             "POSTGRES_PASSWORD": "test@only"}, clear=True)
    def test_local_defaults_and_hosted_settings(self, _):
        local = database_url()
        self.assertEqual((local.host, local.port), ("127.0.0.1", 55432))
        self.assertNotIn("sslmode", local.query)

        os.environ.update(POSTGRES_HOST="db.example.org", POSTGRES_PORT="5432",
                          POSTGRES_SSLMODE="verify-full")
        remote = database_url()
        self.assertEqual((remote.host, remote.port), ("db.example.org", 5432))
        self.assertEqual(remote.query["sslmode"], "verify-full")
        self.assertNotIn(remote.password, str(remote))
