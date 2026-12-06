#!/usr/bin/env bash
# One command to check and run powercast.
#   ./run.sh                 # checks, then the default demo
#   SKIP_CHECKS=1 ./run.sh   # demo only
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

if [ "${SKIP_CHECKS:-0}" != "1" ]; then
  echo "== checks"
  uv run --locked ruff check .
  uv run --locked pytest -q
fi

echo "== run"
uv run --locked powercast demo
