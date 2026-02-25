#!/usr/bin/env bash
set -euo pipefail

ROOT="/Users/sarathsahadevan/Documents/Projects/TheBrain/brain_factory"
VENV="$ROOT/.venv"
TASK="${1:-Build an autonomous coding assistant with planning, critique, simulation, and reflection}"
ROUNDS="${2:-2}"

cd "$ROOT"

if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"

python -m pip install -U pip
python -m pip install -r "$ROOT/requirements.txt"

PYTHONPATH=. python "$ROOT/train/download_datasets.py"
PYTHONPATH=. python "$ROOT/train/train_modules.py"
PYTHONPATH=. python "$ROOT/inference/run_brain.py" --task "$TASK" --rounds "$ROUNDS"
