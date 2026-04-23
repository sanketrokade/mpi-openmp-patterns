#!/usr/bin/env bash
# Run the SAXPY thread-scaling benchmark.
# Usage: ./run_benchmark.sh
# Output: results.csv in the current directory.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

make --silent

echo "Running SAXPY thread-scaling benchmark..."
./saxpy > results.csv

echo "Wrote $HERE/results.csv"
echo "Rows: $(($(wc -l < results.csv) - 1))"
