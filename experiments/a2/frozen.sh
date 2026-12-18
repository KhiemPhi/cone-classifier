#!/bin/bash
# Frozen arms after CV: 100-task runs, scarcity, 50-task runs (two jobs at a time), then the oracle runs one at a time (they use 3 image workers).
# Finished outputs are skipped, so it can be restarted. Every job is attempted; failures are listed at the end.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2 PYTHONPATH=.; PY=~/venvs/cone-a1/bin/python; LOG=~/research/logs/phaseA2; mkdir -p $LOG/runs $LOG/results
[ -f $LOG/selected.json ] || { echo "FAILED no selected.json"; exit 1; }
one() { f=${1}_${2//:/_}; [ -f $LOG/results/$f.npz ] && return 0; $PY -u -m experiments.a2.evaluate $1 $2 > $LOG/runs/$f.log 2>&1 && echo "done $f $(date +%T)" || { echo "FAILED $f $(date +%T)"; return 1; }; }
export -f one; export PY LOG; bad=0
{ for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do echo main $d:$s:100; done; done
  for s in 1993 1994 1995; do echo scarcity imagenetr:$s:100; done
  for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do echo main $d:$s:50; done; done; } | xargs -P 2 -L 1 bash -c 'one $0 $1' || bad=1
for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do one oracle $d:$s:100 || bad=1; done; done
[ $bad = 0 ] && echo "=== FROZEN FINISHED $(date)" || echo "=== FROZEN ENDED WITH FAILED JOBS $(date)"
