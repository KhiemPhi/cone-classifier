#!/usr/bin/env bash
# Phase A1: trajectory then evaluation for each dataset:seed given, in order. Resumable.
# Usage: PY=/path/to/python bash experiments/a1/run.sh imageneta:1993 imagenetr:1993 ...
set -euo pipefail
cd "$(dirname "$0")/../.."
for job in "$@"; do d=${job%:*}; s=${job#*:}
  "${PY:-python}" -m experiments.a1.trajectory --dataset "$d" --seed "$s" 2>&1 | { grep --line-buffered -E 'TASK [0-9]*0/|resuming|Error|Traceback|assert' || true; }
  "${PY:-python}" -m experiments.a1.evaluate --dataset "$d" --seed "$s"
done
