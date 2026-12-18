#!/usr/bin/env bash
# Experiment 2 on all nine 100-task runs, then the report. Finished runs are skipped.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2; O=../../logs/phaseA1/oracle
for s in 1993 1994 1995; do for d in imageneta cub200 imagenetr; do
  [ -e $O/oracle_${d}_${s}_t100.json ] && { echo "--- have $d $s"; continue; }
  nice -n 5 "$PY" -m experiments.a1.oracle $d:$s:100 2>&1 | grep -E 'encoded|DONE|Error|error'; [ -e $O/oracle_${d}_${s}_t100.json ] || echo "!!! FAILED $d $s"; done; done
"$PY" -m experiments.a1.oracle_report && echo "=== ORACLE FINISHED $(date -u '+%F %T')" || echo "!!! REPORT FAILED"
