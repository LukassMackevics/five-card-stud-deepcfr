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
export PYTHONUNBUFFERED=1
"$PYTHON_BIN" -m evaluation.run_final_comparison "$@"
