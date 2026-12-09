#!/usr/bin/env bash
# Local (non-Docker) dev runner. Uses the user/site Python where fastapi is
# installed; set PORT to change the listen port.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 -m uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}" "$@"
