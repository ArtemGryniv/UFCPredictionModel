"""Run one bounded workload, preserve k6's exit status and export a compact report."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
PUBLIC = "https://octagonanalytics.denmarkeast.cloudapp.azure.com"
CAPACITY_RATES = (100, 125, 150, 175, 200, 225, 250)
PROFILES = {
    "smoke": (1, 30),
    "baseline": (5, 60),
    "light": (10, 60),
    "moderate": (25, 120),
    "heavy": (50, 120),
    "target": (100, 180),
    "stress": (125, 120),
    "soak": (5, 900),
}


def scenario_for(profile, rate, quick):
    seconds_per_stage = 2 if quick else 30
    common = dict(timeUnit="1s", preAllocatedVUs=min(40, max(5, rate)), gracefulStop="3s")

    if profile == "stress":
        targets = [2, 4, 6, 8] if quick else [50, 75, 100, 125]
        stages = [dict(duration=f"{seconds_per_stage}s", target=t) for t in targets]
        return dict(common, executor="ramping-arrival-rate", startRate=1 if quick else 25, stages=stages)

    if profile == "capacity":
        duration = 5 if quick else 30
    else:
        duration = max(6, 10 // rate) if quick else PROFILES[profile][1]
    return dict(common, executor="constant-arrival-rate", duration=f"{duration}s", rate=rate)


def concurrency(samples):
    # Reconstruct overlapping HTTP calls, excluding k6's response validation time.
    events = []
    with samples.open() as stream:
        for line in stream:
            point = json.loads(line)
            if point["type"] != "Point" or point["metric"] != "request_wall_ms":
                continue
            data = point["data"]
            end = datetime.fromisoformat(data["time"].replace("Z", "+00:00")).timestamp()
            start = end - max(1, data["value"]) / 1000
            events.extend([(start, 1), (end, -1)])

    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(peak, active)
    return peak


def run_stage(args, rate, folder):
    scenario = scenario_for(args.profile, rate, args.quick)
    target = PUBLIC if args.production else f"http://127.0.0.1:{args.port}"
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("K6_") and not key.lower().endswith("_proxy")}
    env.update(TARGET=target, WORKLOAD=args.workload, SCENARIO=json.dumps(scenario),
               PUBLIC_RUN="yes" if args.production else "no")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    summary = folder / "summary.json"
    report = dict(started_utc=stamp, target=target, profile=args.profile, workload=args.workload,
                  quick=args.quick, scenario=scenario)

    with tempfile.TemporaryDirectory() as tmp:
        samples = Path(tmp) / "samples.json"
        command = ["k6", "run", "--quiet", "--no-usage-report", "--summary-export", str(summary),
                   "--out", f"json={samples}", str(ROOT / "scripts/benchmark.js")]
        result = subprocess.run(command, env=env)
        if not summary.exists():
            raise SystemExit(result.returncode or 1)

        metrics = json.loads(summary.read_text())["metrics"]
        valid = metrics.get("valid_requests", {})
        report.update(exit_code=result.returncode, successful_rps=valid.get("rate", 0),
                      successes=valid.get("count", 0), requests=metrics.get("http_reqs", {}).get("count", 0),
                      dropped=metrics.get("dropped_iterations", {}).get("count", 0),
                      error_rate=metrics.get("invalid_responses", {}).get("value"),
                      estimated_peak_in_flight=concurrency(samples))
        report["latency_ms"] = {key: value for key, value in metrics.get("request_wall_ms", {}).items()
                                if key != "thresholds"}

    print(folder)
    print(json.dumps(report, indent=2))
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def stop_reason(report, baseline):
    if report["dropped"] or report["error_rate"] != 0:
        return "Dropped iterations or invalid responses"
    if report["exit_code"] or not report["successes"]:
        return "Incomplete run or failed k6 threshold"

    latency = report["latency_ms"]
    if not all(key in latency for key in ("med", "p(95)", "p(99)")):
        return "Missing latency measurements"

    if baseline is not None and latency["p(95)"] >= max(2 * baseline, baseline + 5):
        return "p95 at least doubled and increased by at least 5 ms"
    return None


def capacity(args, folder):
    rates = (2, 4, 6) if args.quick else CAPACITY_RATES
    rows = []
    baseline = None

    for rate in rates:
        if rate > args.max_rate:
            break
        if rows and not args.quick:
            time.sleep(10)

        print(f"Starting {rate} RPS", flush=True)
        report = run_stage(args, rate, folder / f"{rate}-rps")
        reason = stop_reason(report, baseline)
        latency = report["latency_ms"]
        rows.append({
            "offered_rps": rate,
            "successful_rps": report["successful_rps"],
            "p50_ms": latency.get("med"),
            "p95_ms": latency.get("p(95)"),
            "p99_ms": latency.get("p(99)"),
            "dropped": report["dropped"],
            "error_rate": report["error_rate"],
            "stop_reason": reason,
        })
        (folder / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")

        print("Offered   Valid/s   p50 ms   p95 ms   p99 ms   Drops")
        for row in rows:
            values = [row[key] for key in ("successful_rps", "p50_ms", "p95_ms", "p99_ms")]
            stats = " ".join(f"{v:8.2f}" if v is not None else "       -" for v in values)
            print(f"{row['offered_rps']:7}  {stats}  {row['dropped']:6}")
        if reason:
            print(f"Stopped at {rate} RPS: {reason}. Check both VMs before repeating.")
            return report["exit_code"] or 1
        if baseline is None:
            baseline = latency["p(95)"]

    print("Reached the configured limit without triggering a stop.")
    return 0


def run(args):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = ROOT / "results" / f"{stamp}-{args.profile}-{args.workload}"
    if args.profile == "capacity":
        return capacity(args, folder)

    rate = args.soak_rate or PROFILES[args.profile][0]
    report = run_stage(args, min(5, rate) if args.quick else rate, folder)
    return report["exit_code"] or int(not report["successes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*PROFILES, "capacity"])
    parser.add_argument("workload", choices=["health", "search", "predictions", "mixed"])
    parser.add_argument("--quick", action="store_true", help="Short local validation only")
    parser.add_argument("--soak-rate", type=int, choices=range(1, 101))
    parser.add_argument("--max-rate", type=int, choices=CAPACITY_RATES,
                        help="Last 30-second capacity step, in RPS (default 150)")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--port", type=int, default=18137)
    destination.add_argument("--production", action="store_true", help="Send traffic to the public deployment")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535 or (args.quick and args.production):
        parser.error("Invalid local port or non-local quick run")
    if args.soak_rate and args.profile != "soak":
        parser.error("--soak-rate only applies to soak")
    if args.max_rate and args.profile != "capacity":
        parser.error("--max-rate only applies to capacity")
    if args.profile == "capacity" and args.workload != "predictions":
        parser.error("capacity only supports predictions")
    args.max_rate = args.max_rate or 150

    raise SystemExit(run(args))
