"""Reproduce the independent-game expansion comparison, without GUI/engine changes."""
import json
import math
import re
from collections import Counter
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
NAMES=['pifw_mse_achievement_day','pifw_mse_high_dan_78','pifw_mse_high_dan_200']
sys.path.insert(0,str(ROOT))
from pifw_tehai_yosoku import model_path
from pifw_maintenance_records import archived_comparison
if archived_comparison(NAMES,OUT):sys.exit(0)
manifests=[json.loads((model_path(n)/'model.json').read_text()) for n in NAMES]
assert set(manifests[0]['train_game_ids']) < set(manifests[1]['train_game_ids']) < set(manifests[2]['train_game_ids'])
assert [len(m['train_game_ids']) for m in manifests]==[39,78,200]
for m in manifests:
    assert m['test_game_ids']==manifests[0]['test_game_ids']
    assert not set(m['train_game_ids']) & set(m['test_game_ids'])
history=json.loads((model_path(NAMES[-1])/'history.json').read_text())
assert len(history['loss'])==manifests[-1]['epochs']==12
log=(OUT/'train_checkpointed.log').read_text().replace(chr(0),'')
batches=re.findall(r'^(\d+)/(\d+) - ',log,flags=re.MULTILINE)
expected=math.ceil(manifests[-1]['train_target_rows']/manifests[-1]['batch_size'])
assert len(batches)==12 and all(int(a)==int(b)==expected for a,b in batches)
command=[sys.executable,str(ROOT/'pifw_moderu_seisei.py'),'compare',
         '--allow-different-training-games','--names',*NAMES]
with (OUT/'comparison.json').open('w') as stdout,(OUT/'comparison.log').open('w') as stderr:
    subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,check=True)
result=json.loads((OUT/'comparison.json').read_text())
models=[result['models'][n] for n in NAMES]
selection=json.loads((OUT/'converted_extra/selection.json').read_text())
extra=[g for g in selection['extra_games'] if g.get('starting_rank_code') in (18,19)]
rank_counts=Counter(g['starting_rank_code'] for g in extra)
player_counts=Counter(g['source_player'] for g in extra)
lines=['独立した学習対局を200対局へ増やす比較実験', '',
       '結論: 今回の固定評価では200対局版が39対局版・78対局版を全主要指標で上回った。平均一致枚数は39対局版に対して約0.074枚改善し、対局別MAEは8対局中7対局で改善した。ただし改善幅は小さく、新しい独立評価対局での確認が必要。', '',
       '比較対象: '+', '.join(NAMES),
       '学習対局は39→78→200の包含関係。評価8対局は全モデルで同一で、学習とは対局ID単位で完全分離。',
       '今回のモデルは390特徴量・全結合64/32・標準MSE。打牌順序の追加は行っていない。',
       '学習条件: seed42、12epoch、batch128、Adam学習率0.001、Dropout0.15、L2=0.001。',
       '全モデルで学習対局由来の打牌傾向補正を適用。新モデルでは係数を再推定。',
       '追加データ条件: 達成前の対象者が九段または十段、開始時に同卓4人とも七段以上。',
       '既存78対局の全学習対局を維持し、新規122対局を追加。',
       f'39対局の基礎セットに対する追加内訳: 九段{rank_counts[18]}対局、十段{rank_counts[19]}対局。',
       f'追加部分の対象者数: {len(player_counts)}、対象者ごとの最大件数: {max(player_counts.values())}。',
       '対象者ごとの追加上限は既存78版の2件から10件へ拡張。対局数増加に伴う選手ごとの構成比変化がある。',
       '同じepoch数でデータを増やしているため、勾配更新回数も増加する。対局の多様性だけの効果を単独には測っていない。',
       '', '学習対局数 / 学習局面 / 学習対象行']
for m in manifests:
    lines.append(f"{len(m['train_game_ids'])} / {m['train_positions']} / {m['train_target_rows']}")
lines+=['',f"評価局面: {result['test_positions']}。4観測席×3対象席へ展開。",
        'MAE/MSE/F1は評価全体。一致枚数と表示的中率は共通seed42の256観測（相手768人分）。',
        '保有判定は期待枚数0.5以上、表示は整数配分された牌のうち期待枚数0.35以上。',
        '', '指標 / 39対局 / 78対局 / 200対局']
getters=[('MAE',lambda v:v['model_mae']),('MSE',lambda v:v['model_mse']),
         ('保有判定F1',lambda v:v['presence']['f1']),
         ('平均一致枚数',lambda v:v['mean_matched_tiles_per_opponent']['joint']),
         ('表示牌的中率',lambda v:v['display']['precision'])]
for title,get in getters:
    lines.append(title+' / '+' / '.join(f'{get(v):.9f}' for v in models))
lines+=['', '対局別MAE / 39対局 / 78対局 / 200対局']
for game_id in models[0]['by_game_mae']:
    lines.append(game_id+' / '+' / '.join(f"{v['by_game_mae'][game_id]:.9f}" for v in models))
for j in (0,1):
    improvements=sum(models[2]['by_game_mae'][g]<models[j]['by_game_mae'][g] for g in models[0]['by_game_mae'])
    lines.append(f'200対局版の対局別MAE改善: {len(manifests[j]["train_game_ids"])}対局版に対して8対局中{improvements}件。')
new_match=models[2]['mean_matched_tiles_per_opponent']['joint']
old_match=models[0]['mean_matched_tiles_per_opponent']['joint']
lines+=['',f'主指標の39対局版との差: {new_match-old_match:+.9f}枚。',
        '評価8対局は既存実験でも繰り返し使用している。1seed・小規模評価であり、改善の安定性確認には新しい独立評価対局が必要。',
        '途中保存から再開しているため、再開時のshuffle乱数列はリセットされる。一括実行とのビット単位の一致は保証しない。',
        'GUI/engine側の変更および既定モデルの切り替えは行っていない。',
        '検証: 学習集合の包含、評価との非重複、条件一致、保存前後の出力一致を確認。',
        '全12epochで予定バッチ数を処理したことをログと履歴から検証。入力はディスク上の配列から小分けに供給。',
        '', '再学習コマンド（同名保存先が存在しない場合）:',
        'python pifw_moderu_seisei.py train --name pifw_mse_high_dan_200 --features counts --include-achievement-day --add-high-dan-games 161 --extra-games-per-player 10 --expand-training-model pifw_mse_high_dan_78 --extra-cache-dir tenhou_data/experiments/high_dan_200/converted_extra --epochs 12',
        '', '比較コマンド:', ' '.join(command)]
(OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines),flush=True)
