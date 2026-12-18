#!/usr/bin/env bash
# Phase A1 queue: for each dataset:seed:tasks, trajectory, then evaluation at the original lam (0.01) and at lam 1.
# A failed job is reported and the queue moves on; a job is skipped if < 2 GB of disk is free. Resumable.
# Usage: PY=/path/to/python bash experiments/a1/queue.sh cub200:1994:100 imagenetr:1993:50 ...
cd "$(dirname "$0")/../.."
for job in "$@"; do IFS=: read -r d s t <<< "$job"; export A1_TASKS=$t
  if [ "$(df --output=avail -k . | tail -1)" -lt 2000000 ]; then echo "=== FAILED $job: less than 2 GB of disk free"; continue; fi
  echo "=== START $job $(date -u '+%F %T')"
  if bash experiments/a1/run.sh "$d:$s" && "${PY:-python}" -m experiments.a1.evaluate --dataset "$d" --seed "$s" --lam 1
  then echo "=== DONE $job $(date -u '+%F %T')"; else echo "=== FAILED $job $(date -u '+%F %T')"; fi
done
echo "=== QUEUE FINISHED"
