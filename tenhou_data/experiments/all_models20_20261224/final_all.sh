#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"; exec 9>run.lock; flock -n 9 || { echo 実行中; exit 1; }
P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"; S="2026121301 2026121302 2026121303"
[ -f selection.json ] || $P freeze.py
[ -f final_complete.json ] || $P final_data.py
[ -f cache/final/game.npy ] || $P data_cache.py final
[ -f cache/final_f.npy ] || $P final_base.py
for s in $S; do for c in standard old research nocut; do $P hand.py predict $c $s final; done; done
$P ref_hand.py
for s in $S; do $P score_hand.py standard_$s old_$s research_$s nocut_$s prev-standard_$s prev-old_$s prev-research_$s; done
$P final_predict.py
for k in hand state danger; do $P evaluate.py $k; done
date '+最終評価終了 %F %T'
