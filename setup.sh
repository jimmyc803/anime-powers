#!/usr/bin/env bash
# One-command setup: ./setup.sh
# Creates .venv with Python 3.12 (or 3.11), installs dependencies, downloads the hand model.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for candidate in python3.12 python3.11; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
  done
fi
if [[ -z "$PY" ]]; then
  echo "Need Python 3.11 or 3.12 (MediaPipe has no wheels for older versions)."
  echo "On macOS: brew install python@3.12   then re-run ./setup.sh"
  exit 1
fi

echo "Using $($PY --version)"
[[ -d .venv ]] || "$PY" -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements-dev.txt
.venv/bin/python scripts/download_models.py

echo
echo "Setup done. Start it with:"
echo "  source .venv/bin/activate && python main.py"
