#!/bin/bash
# Resumable: finished models are skipped. Final games are never touched here.
set -e
cd "$(dirname "$0")"; PY="/home/p-user/WSL/venv/bin/python -B"
[ -f cache/train_y.npz ] || $PY features.py train 2>&1 | grep positions
export TF_CPP_MIN_LOG_LEVEL=2
for s in 2026122301 2026122302 2026122303; do for v in C B A R; do
  $PY ron_train.py $v $s > train_${v}_$s.log 2>&1; done; done
echo finished; tail -qn 1 train_?_*.log
