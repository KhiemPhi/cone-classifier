#!/usr/bin/env bash
# Attribution stage (PROTOCOL.md). Waits for the training queue (pid $1) where needed. Finished steps are skipped on a restart.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=2; Q=$1; PY=${PY:-python}; R=../..; O=$R/logs/phaseA1/attribution; mkdir -p $O
step() { out=$1; shift; [ -e "$O/$out" ] && { echo "--- have $out"; return; }; echo "--- $(date -u '+%F %T') $*"; nice -n 5 "$PY" -m "$@" 2>&1 | grep -vE 'Warning|return fit_method'; [ -e "$O/$out" ] || echo "!!! FAILED $out"; }
trained() { while [ ! -e "$R/logs/phaseA1/$1_t$3/$2/lam1/results.json" ]; do kill -0 "$Q" 2>/dev/null || { echo "!!! MISSING RUN $1 $2 $3"; return 1; }; sleep 20; done; }
[ -e $R/logs/phaseA1/imageneta_t100/1993/lam1/results.json ] || "$PY" -m experiments.a1.evaluate --dataset imageneta --seed 1993 --lam 1 | tail -1
"$PY" -m experiments.a1.train_features imageneta:1993:100 imagenetr:1993:100 cub200:1993:100 2>&1 | grep -E 'relative|exists|Error'
for d in imageneta cub200 imagenetr; do step cv_${d}_1993_t100.done experiments.a1.geometry $d:1993:100 --cv; done
for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do trained $d $s 100 || continue
  step audit_${d}_${s}_t100.json experiments.a1.audit $d:$s:100; step geometry_${d}_${s}_t100.done experiments.a1.geometry $d:$s:100
  step regular_${d}_${s}_t100.npz experiments.a1.regular $d:$s:100; [ $d = imagenetr ] && step classsize_${d}_${s}_t100.npz experiments.a1.classsize $d:$s:100; done; done
echo "=== T100 FINISHED $(date -u '+%F %T')"
for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do trained $d $s 50 || continue
  step audit_${d}_${s}_t50.json experiments.a1.audit $d:$s:50; step geometry_${d}_${s}_t50.done experiments.a1.geometry $d:$s:50; done; done
while kill -0 "$Q" 2>/dev/null; do sleep 20; done
step latency.json experiments.a1.latency imagenetr
echo "=== ATTRIBUTION FINISHED $(date -u '+%F %T')"
