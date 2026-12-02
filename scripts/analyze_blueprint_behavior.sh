#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
OS="$ROOT/open_spiel"
if [[ -d "$OS" ]]; then
    export PYTHONPATH="$ROOT:$OS:$OS/build/python:${PYTHONPATH:-}"
else
    export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
fi
# Prevent each CPU worker from starting its own large BLAS thread pool.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

DECISIONS_FILE="${DECISIONS_FILE:-results/blueprint_final/decisions.csv}"
if [[ ! -f "$DECISIONS_FILE" ]]; then
    echo "Input file not found: $DECISIONS_FILE" >&2
    echo "Available decisions.csv files:" >&2
    find results -type f -name decisions.csv -print >&2 || true
    echo 'Override with DECISIONS_FILE=results/your_run/decisions.csv' >&2
    exit 2
fi

"$PYTHON_BIN" -m evaluation.behavior_analysis "$DECISIONS_FILE" "$@"
