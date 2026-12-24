#!/bin/bash
set -eo pipefail; cd "$(dirname "$0")"; P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"
for s in freeze select extract cache base hand predict evaluate; do [ -f done_$s ] || { $P final.py $s; touch done_$s; date "+$s 終了 %T"; }; done
