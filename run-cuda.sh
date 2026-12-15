#!/usr/bin/env bash
cd "$(dirname "$0")"
if [ -z "${VIRTUAL_ENV:-}" ] && [ -x "venv/bin/python" ]; then
  PYTHON_EXE="venv/bin/python"
else
  PYTHON_EXE="${PYTHON_EXE:-python}"
fi
exec "$PYTHON_EXE" run.py --execution-provider cuda "$@"
