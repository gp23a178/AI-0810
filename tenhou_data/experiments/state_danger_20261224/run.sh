#!/bin/bash
set -eo pipefail; cd "$(dirname "$0")"; exec 9>run.lock; flock -n 9 || exit 1
P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"; S="2026121301 2026121302 2026121303"; date '+開始 %T'
$P hand_new.py train development; date '+手牌予測の計算終了 %T'
for s in $S; do $P fit_new.py state $s; done; date '+相手情報の学習終了 %T'
for s in $S; do $P fit_new.py danger $s; done; date '+全学習終了 %T'
