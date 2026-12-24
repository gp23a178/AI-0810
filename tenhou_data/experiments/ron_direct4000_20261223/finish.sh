#!/bin/bash
# After all 12 fits: freeze on development, then open final once.
set -eo pipefail
cd "$(dirname "$0")"; PY="/home/p-user/WSL/venv/bin/python -B"; export WORKERS=3 TF_CPP_MIN_LOG_LEVEL=2
until [ "$(ls models/*/complete.json 2>/dev/null | wc -l)" = 12 ]; do pgrep -f pipeline.sh >/dev/null || { echo training stopped; exit 1; }; sleep 10; done
[ -f selection.json ] || $PY ron_evaluate.py freeze
[ -f final_complete.json ] || $PY prepare.py final
[ -f cache/final_y.npz ] || $PY features.py final
[ -f cache/final_S.npy ] || $PY ron_evaluate.py final_sampling
[ -f results.json ] || $PY ron_evaluate.py final
