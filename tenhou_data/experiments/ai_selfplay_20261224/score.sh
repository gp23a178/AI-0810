#!/bin/bash
# 記録フォルダ名を1つ受け取り、変換→入力作成→3つの手牌予測→相手情報・危険牌→役を順番に採点する（同時には動かさない）
set -eo pipefail; cd "$(dirname "$0")"; N=$1; H=$PWD; E=$(dirname "$H"); P="nice -n 10 /home/p-user/WSL/venv/bin/python -B"; K=$H/work/$N; mkdir -p $K/danger $K/hand
for d in three_stage_20261224 all_models20_20261224 ron_direct4000_20261223; do ln -sfn $E/$d $K/$d; done
$P convert.py $N $K/games.zip; $P extract.py $K/games.zip $K/danger; $P yaku.py $K/games.zip $K/yaku.json
cp $E/state_danger_20261224/{final_eval.py,hand_new.py} $K/danger/; for f in models selection.json; do ln -sfn $E/state_danger_20261224/$f $K/danger/$f; done
ln -sfn $K/danger/data/final $K/hand/data; ln -sfn $K/danger/final_complete.json $K/hand/final_complete.json; ln -sfn $E/three_stage_20261224/protocol.json $K/hand/protocol.json
(cd $K/hand; $P $E/three_stage_20261224/score.py)
cd $K/danger; for s in cache base; do $P final_eval.py $s; done; $P hand_new.py final; for s in old_hand predict evaluate; do $P final_eval.py $s; done
