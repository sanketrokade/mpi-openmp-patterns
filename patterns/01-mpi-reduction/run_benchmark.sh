#!/usr/bin/env bash
# Run the reduction benchmark at a given process count.
# Usage: ./run_benchmark.sh <n_procs>
# Output: results.csv in the current directory.

set -euo pipefail

NPROCS="${1:-4}"
HERE="$(cd "$(dirname "$0")" && pwd)"

cd "$HERE"
make --silent

echo "Running with $NPROCS processes..."
mpirun --oversubscribe -np "$NPROCS" ./reduction > results.csv

echo "Wrote $HERE/results.csv"
echo "Rows: $(($(wc -l < results.csv) - 1))"
