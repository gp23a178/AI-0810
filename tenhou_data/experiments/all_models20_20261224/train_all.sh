#!/bin/bash
# 学習を1つずつ順番に実行。完了済みは飛ばす。最終評価の対局には触れない。
set -eo pipefail
cd "$(dirname "$0")"; exec 9>run.lock; flock -n 9 || { echo 実行中; exit 1; }
P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"; S="2026121301 2026121302 2026121303"; date '+開始 %F %T'
for s in $S; do for c in standard old research nocut; do $P hand.py train $c $s; done; done; date '+手牌予測の学習終了 %T'
for s in $S; do for c in old research nocut; do for r in train development; do $P hand.py predict $c $s $r; done; done; done; date '+手牌予測の計算終了 %T'
for s in $S; do for c in standard research score nocut; do $P state.py $c $s; done
  for c in research nocut; do for h in half0 half1; do $P state.py $c $s $h; done; for r in train development; do $P state.py tenpai $c $s $r; done; done; done; date '+手牌状態の学習終了 %T'
for s in $S; do for c in standard oldhand research score nocut; do $P danger.py $c $s; done; done; date '+全学習終了 %F %T'
