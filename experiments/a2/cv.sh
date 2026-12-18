#!/bin/bash
# Training-only CV: stage 1 on both datasets in parallel, selection, then stage 2. Stops at the first failure.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2 PYTHONPATH=.; PY=~/venvs/cone-a1/bin/python; LOG=~/research/logs/phaseA2
for s in 1 2; do
  pids=(); for d in imageneta imagenetr; do $PY -u -m experiments.a2.cv $s $d > $LOG/cv${s}_$d.log 2>&1 & pids+=($!); done
  for p in "${pids[@]}"; do wait $p || { echo "FAILED stage $s $(date)"; exit 1; }; done
  $PY -m experiments.a2.cv select $s || { echo "FAILED select $s $(date)"; exit 1; }
done
echo "=== CV FINISHED $(date)"
