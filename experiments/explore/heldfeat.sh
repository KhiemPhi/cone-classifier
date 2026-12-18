#!/bin/bash
# Training-image features under the final router for the held-out runs (inference only). Waits for the A3 50-task stage first.
cd "$(dirname "$0")/../.." || exit 1
while pgrep -f experiments/a3_matched/run.sh >/dev/null; do sleep 3; done
exec ~/venvs/cone-a1/bin/python -m experiments.a1.train_features {imageneta,cub200,imagenetr}:{1994,1995}:100
