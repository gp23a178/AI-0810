#!/bin/bash
set -eo pipefail; cd "$(dirname "$0")"; exec 9>run.lock; flock -n 9 || exit 1
P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"; S="2026121301 2026121302 2026121303"; date '+開始 %T'
for s in $S; do $P fit.py state $s; done; date '+テンパイ確率のモデル終了 %T'
for s in $S; do $P fit.py danger $s; done; date '+全学習終了 %T'
