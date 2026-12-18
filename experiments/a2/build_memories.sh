#!/usr/bin/env bash
# Final-session memories (rays with populations) for the A2 phases 1-3 checks.
cd "$(dirname "$0")/../.."; export OMP_NUM_THREADS=3
for j in imagenetr:1993 imageneta:1993 cub200:1993; do
  "$PY" -c "import sys,time; t=time.time(); from experiments.a2 import engine as E; d,s=sys.argv[1].split(':'); m=E.final_memory(d,int(s)); print('DONE',sys.argv[1],f'{time.time()-t:.0f}s','dropped',m['dropped'],flush=True)" $j 2>&1 | grep --line-buffered -vE 'Warn|return fit'
done
echo "=== MEMORIES FINISHED"
