#!/bin/bash
# After the frozen runs end: retry failed jobs, latency of the frozen arms alone on the idle machine, then the tables. Failures are reported, not hidden.
cd "$(dirname "$0")/../.."; export PYTHONPATH=.; PY=~/venvs/cone-a1/bin/python; LOG=~/research/logs/phaseA2
until grep -qE "FROZEN FINISHED|FROZEN ENDED|FAILED no selected|FAILED: CV" $LOG/frozen.log; do sleep 5; done
grep -qE "FAILED no selected|FAILED: CV" $LOG/frozen.log && { echo "FAILED: no frozen runs"; exit 1; }
# Second pass for jobs that failed in the first one (frozen.sh skips finished outputs), so the tables see every run.
if grep -q "FROZEN ENDED" $LOG/frozen.log; then echo "retry $(date)"; experiments/a2/frozen.sh > $LOG/frozen_retry.log 2>&1; cat $LOG/frozen_retry.log
  grep -q "FROZEN FINISHED" $LOG/frozen_retry.log || { echo "FAILED report not built: runs still missing"; exit 1; }; fi
jobs=(); for s in 1993 1994 1995; do for d in imageneta imagenetr cub200; do jobs+=($d:$s:100); done; done
$PY -u -m experiments.a2.sensitivity "${jobs[@]}" > $LOG/sensitivity.log 2>&1 && $PY -m experiments.a2.sensitivity report || echo "FAILED sensitivity $(date)"
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "FAILED latency: GPU in use, not measured"; else
  $PY -u -m experiments.a2.latency_arms > $LOG/latency_arms.log 2>&1 && echo "latency done $(date)" || echo "FAILED latency $(date)"; fi
$PY -m experiments.a2.report && echo "=== FINISH DONE $(date)" || echo "FAILED report $(date)"
