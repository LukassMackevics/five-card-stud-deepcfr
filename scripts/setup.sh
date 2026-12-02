#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$ROOT"

# Do not allow an older OpenSpiel checkout from the user's shell environment
# to leak into this project.
if [[ -n "${PYTHONPATH:-}" ]]; then
  echo "Ignoring inherited PYTHONPATH for an isolated project setup."
fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1

echo "[1/6] Checking repository structure and OpenSpiel change audit..."
"$PYTHON_BIN" "$ROOT/scripts/check_repository.py"

echo "[2/6] Checking build tools..."
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "Python executable not found: $PYTHON_BIN"; exit 1; }
command -v cmake >/dev/null 2>&1 || { echo "cmake is required."; exit 1; }

if command -v clang++ >/dev/null 2>&1; then
  export CXX="${CXX:-clang++}"
elif command -v g++ >/dev/null 2>&1; then
  export CXX="${CXX:-g++}"
else
  echo "A C++ compiler is required (clang++ or g++)."
  exit 1
fi

echo "Python: $($PYTHON_BIN --version 2>&1)"
echo "C++ compiler: $CXX"

if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  echo "WARNING: no active virtualenv/conda environment detected."
fi

echo "[3/6] Installing project Python dependencies..."
"$PYTHON_BIN" -m pip install -r "$ROOT/requirements.txt"

echo "[4/6] Preparing OpenSpiel external source dependencies..."
cd "$ROOT/open_spiel"
bash ./install.sh "$PYTHON_BIN"

echo "[5/6] Building/installing the included modified OpenSpiel source..."
"$PYTHON_BIN" -m pip install -e .

cd "$ROOT"
echo "[6/6] Verifying the complete thesis environment..."
export PYTHONPATH="$ROOT:$ROOT/open_spiel:$ROOT/open_spiel/build/python"
"$PYTHON_BIN" "$ROOT/scripts/verify_environment.py"

echo
echo "SETUP COMPLETE"
echo "Next run: bash scripts/run_smoke.sh"
