#!/usr/bin/env bash
# Main tables, five class orders each; finished runs are skipped. Usage: bash scripts/run_all.sh [gpu] [config name ...]
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:-0}; shift || true
names=("$@"); [ ${#names[@]} -gt 0 ] || names=(imageneta{,_t20,_t50} imagenetr{,_t20,_t50} cub200{,_t20,_t50} cifar100{,_t20,_t50} vtab)
for n in "${names[@]}"; do for s in 1993 1994 1995 1996 1997; do
  out=$(python -c "import json;c=json.load(open('configs/$n.json'));print('logs/{dataset}/{init_cls}_{increment}/{model_name}/{prefix}/$s.json'.format(**c))")
  [ -f "$out" ] && { echo "done: $out"; continue; }
  python main.py --device "$gpu" --config "configs/$n.json" --seed "$s"
done; done
python scripts/summarize.py
