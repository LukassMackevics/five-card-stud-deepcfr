#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

EXPECTED_VENV="$ROOT/.venv"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    echo "ERROR: projekta .venv nav aktivizēts."
    echo "Palaid:"
    echo "  source .venv/bin/activate"
    exit 1
fi

if [[ "$(realpath "$VIRTUAL_ENV")" != "$(realpath "$EXPECTED_VENV")" ]]; then
    echo "ERROR: aktivizēta nepareiza virtuālā vide:"
    echo "  $VIRTUAL_ENV"
    echo
    echo "Jāizmanto:"
    echo "  $EXPECTED_VENV"
    exit 1
fi

# Neļaujam vecajam ~/open_spiel vai citam Python ceļam iejaukties.
unset PYTHONPATH
export PYTHONNOUSERSITE=1

# Tikai šī gala projekta moduļi un OpenSpiel.
export PYTHONPATH="$ROOT:$ROOT/open_spiel:$ROOT/open_spiel/build/python"
export PYTHONUNBUFFERED=1

echo "[DEEPCFR] Project: $ROOT"
echo "[DEEPCFR] Python:  $ROOT/.venv/bin/python"

exec "$ROOT/.venv/bin/python" \
    "$ROOT/training/train_deepcfr_72h.py" "$@"
