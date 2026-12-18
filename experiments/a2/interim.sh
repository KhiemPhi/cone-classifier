#!/usr/bin/env bash
# Phases 1-3 of A2, in order; the latency benchmark runs last so that nothing else shares the GPU.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=3; F="grep --line-buffered -vE Warn|return.fit"
run() { echo "--- $(date -u '+%F %T') $*"; "$PY" -m "$@" 2>&1 | grep --line-buffered -vE 'Warn|return fit'; }
# validate, synthetic invariance and exact checks finished in the first pass (06:16 UTC)
for d in imageneta imagenetr; do run experiments.a2.invariance $d; done
run experiments.a2.latency
"$PY" -m experiments.a2.report_interim && echo "=== INTERIM FINISHED $(date -u '+%F %T')"
