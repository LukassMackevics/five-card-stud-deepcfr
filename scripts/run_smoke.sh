#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
# Isolate this repository from legacy OpenSpiel/PYTHONPATH entries.
unset PYTHONPATH
export PYTHONNOUSERSITE=1
OS="$ROOT/open_spiel"
if [[ -d "$OS" ]]; then
    export PYTHONPATH="$ROOT:$OS:$OS/build/python"
else
    export PYTHONPATH="$ROOT"
fi
export PYTHONUNBUFFERED=1
"$PYTHON_BIN" -m evaluation.smoke_test "$@"
