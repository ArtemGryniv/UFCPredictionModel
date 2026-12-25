"""Local-only checks for report generation, profile limits and fail-closed behavior."""
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from performance.run import CAPACITY_RATES, ROOT, PROFILES, capacity, concurrency, scenario_for, stop_reason


class BrokenPrediction(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"fighter_a_probability": 1.2}')

    def log_message(self, *args):
        pass


class RunnerTests(unittest.TestCase):
    def test_capacity_steps(self):
        self.assertEqual(CAPACITY_RATES, tuple(range(100, 251, 25)))
        for rate in CAPACITY_RATES:
            scenario = scenario_for("capacity", rate, False)
            self.assertEqual(scenario["executor"], "constant-arrival-rate")
            self.assertEqual(scenario["duration"], "30s")
            self.assertEqual(scenario["rate"], rate)
            self.assertEqual(scenario["preAllocatedVUs"], 40)

    @patch("builtins.print")
    def test_capacity_stops_on_first_degraded_stage(self, _print):
        args = Namespace(quick=False, max_rate=250)
        good = dict(dropped=0, error_rate=0, exit_code=0, successes=3000,
                    successful_rps=100, latency_ms={"med": 5, "p(95)": 6, "p(99)": 10})
        slow = dict(good, successful_rps=125, latency_ms={"med": 6, "p(95)": 12, "p(99)": 20})
        with TemporaryDirectory() as tmp, patch("performance.run.time.sleep"), \
                patch("performance.run.run_stage", side_effect=[good, slow]) as stage:
            self.assertEqual(capacity(args, Path(tmp)), 1)
            self.assertEqual(stage.call_count, 2)
            rows = json.loads((Path(tmp) / "comparison.json").read_text())
            self.assertEqual([row["offered_rps"] for row in rows], [100, 125])
            self.assertIsNone(rows[0]["stop_reason"])
            self.assertIn("p95", rows[1]["stop_reason"])

        for changes in (dict(dropped=1), dict(error_rate=0.0001), dict(exit_code=99),
                        dict(latency_ms={}), dict(successes=0)):
            self.assertTrue(stop_reason(dict(good, **changes), 6))
        self.assertIsNone(stop_reason(good, 2))

    def test_limits(self):
        for profile, (rate, duration) in PROFILES.items():
            scenario = scenario_for(profile, rate, False)
            self.assertLessEqual(scenario["preAllocatedVUs"], 40)
            if profile == "stress":
                self.assertEqual([s["target"] for s in scenario["stages"]], [50, 75, 100, 125])
                self.assertTrue(all(s["duration"] == "30s" for s in scenario["stages"]))
            else:
                self.assertEqual(scenario["rate"], rate)
                self.assertEqual(scenario["duration"], f"{duration}s")

    def test_full_configurations_without_traffic(self):
        for profile, (rate, _) in PROFILES.items():
            scenario = scenario_for(profile, rate, False)
            for workload in ("predictions", "mixed", "health", "search"):
                with self.subTest(profile=profile, workload=workload):
                    command = [
                        "k6", "inspect", "--execution-requirements",
                        "-e", "TARGET=http://127.0.0.1:18137",
                        "-e", f"WORKLOAD={workload}",
                        "-e", "SCENARIO=" + json.dumps(scenario),
                        ROOT / "scripts/benchmark.js",
                    ]
                    config = json.loads(subprocess.check_output(command))
                    self.assertEqual(config["maxVUs"], scenario["preAllocatedVUs"])

    def test_concurrent_intervals(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "points.json"
            with path.open("w") as file:
                for end in (100, 120, 170):
                    data = {"time": f"2026-01-01T00:00:00.{end}Z", "value": 40}
                    print(json.dumps(dict(type="Point", metric="request_wall_ms", data=data)), file=file)
            self.assertEqual(concurrency(path), 2)

    def test_corpus(self):
        pairs = json.loads((ROOT / "data/matchups.json").read_text())
        self.assertEqual(len(pairs), 30)
        ids = {p[key] for p in pairs for key in ("fighter_a_id", "fighter_b_id")}
        self.assertEqual(len(ids), 60)
        for fighter in ids:
            self.assertRegex(fighter, "^[a-f0-9]{16}$")

    def test_reject_invalid_settings(self):
        for flags in (["--port", "0"], ["--soak-rate", "150"], ["--soak-rate", "5"]):
            result = subprocess.run([sys.executable, ROOT / "run.py", "baseline", "health", *flags],
                                    capture_output=True)
            self.assertEqual(result.returncode, 2)

        for flags in (["capacity", "predictions", "--max-rate", "300"],
                      ["capacity", "mixed"], ["target", "predictions", "--max-rate", "150"]):
            result = subprocess.run([sys.executable, ROOT / "run.py", *flags], capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_bad_200_fails_and_stops_early(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), BrokenPrediction) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                result = subprocess.run(
                    [sys.executable, ROOT / "run.py", "baseline", "predictions",
                     "--port", str(server.server_port)],
                    capture_output=True, text=True, timeout=25,
                )
            finally:
                server.shutdown()

        self.assertNotEqual(result.returncode, 0)
        report = json.loads(result.stdout[result.stdout.index('{\n  "started_utc"'):])
        self.assertEqual(report["error_rate"], 1)
        self.assertEqual(report["successes"], 0)
        self.assertLess(report["requests"], 125)
        self.assertGreater(report["requests"], 0)
