#!/bin/bash
# All A3 (matched) jobs: bin edges and 100-task runs side by side, then the 50-task extension, which starts only if both succeeded.
cd "$(dirname "$0")/../.." || exit 1
PY=~/venvs/cone-a1/bin/python; L=~/research/logs/phaseA3m; export TQDM_DISABLE=1 OMP_NUM_THREADS=2; date +%s > $L/start
$PY -m experiments.a3_matched.compute edges imageneta cub200 imagenetr > $L/edges.log 2>&1 & E=$!
$PY -m experiments.a3_matched.compute run {imageneta,cub200,imagenetr}:{1993,1994,1995}:100 > $L/run100.log 2>&1 & R=$!
ok=1; wait $E || ok=0; wait $R || ok=0; date +%s > $L/mid; [ $ok = 1 ] || { echo "FAILED 100" > $L/status; exit 1; }
echo "100-task jobs complete" > $L/status
$PY -m experiments.a3_matched.reencode {imageneta,cub200,imagenetr}:{1993,1994,1995}:50 > $L/run50.log 2>&1 && echo "all complete" > $L/status || echo "FAILED 50" > $L/status
date +%s > $L/end
