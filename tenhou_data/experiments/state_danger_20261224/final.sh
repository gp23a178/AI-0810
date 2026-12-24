#!/bin/bash
set -eo pipefail; cd "$(dirname "$0")"; P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"
[ -f selection.json ] || $P freeze.py; [ -f datasets.json ] || $P select_final.py; [ -f final_complete.json ] || $P extract.py
[ -f cache/final/game.npy ] || $P final_eval.py cache; [ -f cache/final_f.npy ] || $P final_eval.py base
$P hand_new.py final; for s in old_hand predict evaluate; do $P final_eval.py $s; done; date '+最終評価終了 %T'
