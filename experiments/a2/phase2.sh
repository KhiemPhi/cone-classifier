#!/usr/bin/env bash
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=3
for d in imagenetr imageneta; do "$PY" -m experiments.a2.invariance $d 2>&1 | grep --line-buffered -vE 'Warn|return fit'; done
echo "=== PHASE2 FINISHED $(date -u '+%F %T')"
