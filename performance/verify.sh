#!/usr/bin/env bash
# Short loopback-only validation. Run with the local API on port 18137.
set -eu
cd "$(dirname "$0")"
for workload in predictions search health mixed; do
    python3 run.py baseline "$workload" --quick
done
for profile in smoke light moderate heavy target stress soak; do
    python3 run.py "$profile" mixed --quick
done
python3 run.py capacity predictions --quick
