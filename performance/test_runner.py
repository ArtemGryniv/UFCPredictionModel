"""Local-only checks for report generation, profile limits and fail-closed behavior."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from performance.run import ROOT, PROFILES, concurrency, scenario_for


class BrokenPrediction(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"fighter_a_probability": 1.2}')

    def log_message(self, *args):
        pass


class RunnerTests(unittest.TestCase):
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
