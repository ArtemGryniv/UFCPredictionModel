# Finding where prediction latency rises

Run from the project root with Python 3.10+ and k6 (tested with 2.4.0). The capacity profile
uses the same 30 matchups, HTTPS settings, response checks, 40-worker limit and k6 thresholds
as the target profile. Each rate gets its own k6 process so the latency distribution and
failure counts reset at every step. Initial connection setup is included in each step.

## Local verification

Start FastAPI with your local PostgreSQL configuration on 127.0.0.1:18137. Then run:

```bash
python3 -m unittest performance.test_runner
python3 performance/run.py capacity predictions --quick
```

Quick mode runs 2, 4 and 6 RPS for 5 seconds each without cooldowns. It only works on
loopback. Remove `--quick` for full local steps. Use `--port` for a different local port.

## Live test window

Finish any soak test first. Check both VMs for available CPU credits, normal CPU and memory
usage and adequate disk space. Have a quiet window and monitor the site. Keep one generator
running at a time. From the benchmark VM, run:

```bash
python3 performance/run.py capacity predictions --max-rate 150 --production
```

This sends real traffic to Octagon Analytics. It holds 100, 125 and 150 requests/s for
30 seconds each with 10 seconds of recovery between steps. The default limit is 150.
Only extend the limit after reviewing the previous run. Allowed limits are 100, 125, 150,
175, 200, 225 and 250. Every invocation starts at 100 for a fresh reference. The complete
250 run schedules approximately 36,750 requests over 270 seconds plus report processing.
Stop with Ctrl+C for user impact, depleted CPU credits, sustained swapping or generator overload.

Each stage retains the existing early abort rules (10 dropped iterations, 5% invalid
responses or 1 second p95, with the existing grace periods). Between stages the runner
stops on any drop, invalid response, failed k6 threshold or incomplete metrics. It also
stops if p95 at least doubles AND rises by at least 5 ms relative to the first stage.
For a 6 ms baseline this flags 12 ms, well before the 120 ms latency objective. This
relative warning is a heuristic. A nonzero exit means check the reason before proceeding.

## Reading the results

See `performance/results/<UTC timestamp>-capacity-predictions/comparison.json` for the
table saved after each stage. Each rate subdirectory has the full `report.json` and
`summary.json`. Save this directory before deleting the generator VM.

Compare offered and successful RPS, p50, p95, p99, errors and drops. Compare the stage
timestamps with CPU, swap, and Azure CPU credits on both VMs. Dropped iterations can
indicate a generator limit. Latency and concurrency on an aborted run can exclude
outstanding requests. Treat the last clean rate and first flagged rate as an interval
to investigate. Repeat to confirm. Reaching the cap only establishes a lower bound
for short runs. Use a separate soak to assess sustained performance.
