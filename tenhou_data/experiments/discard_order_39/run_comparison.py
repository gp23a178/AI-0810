"""Reproduce the fixed-split comparison and write a Japanese text report."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
BASE = 'pifw_mse_achievement_day'
NEW = 'pifw_mse_discard_order_tedashi_tsumogiri_39'
sys.path.insert(0,str(ROOT))
from pifw_maintenance_records import archived_comparison
if archived_comparison([BASE,NEW],OUT):sys.exit(0)
command = [sys.executable, str(ROOT/'pifw_moderu_seisei.py'), 'compare',
           '--allow-different-features', '--names', BASE, NEW]
with (OUT/'comparison.json').open('w') as stdout, (OUT/'comparison.log').open('w') as stderr:
    subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=True)
result = json.loads((OUT/'comparison.json').read_text())
a,b = [result['models'][name] for name in (BASE,NEW)]
lines = [
    '打牌順序・手出し・ツモ切りモデルとPIFW既定モデルの比較',
    '', '既定: '+BASE, '新規: '+NEW,
    '学習39対局、評価8対局。対局IDとseed・12epoch・幅64/32・batch128・Adam学習率0.001を一致させた。',
    '既存390特徴量に、予測対象の24打分の牌種one-hot34とツモ切りフラグ各1を追加。合計1230特徴量。',
    '第1打から時系列順。未発生の打牌はゼロ。赤牌は通常牌へ統合。鳴かれた捨て牌も履歴には残す。',
    '相手間をまたぐ全イベントの時系列モデルではなく、対象者の打牌位置を区別する全結合モデル。',
    '両モデルとも学習データ由来の打牌傾向補正を適用。新モデルは同じ6信号で係数を再推定。',
    f"評価局面数: {result['test_positions']}。4視点×3相手へ展開。",
    'MAE/MSE/保有F1は評価全体。一致枚数・表示的中率は共通seed42の256観測（相手768人分）。',
    '', '指標 / 既定 / 新規 / 差（新規−既定）',
]
for label,va,vb in [
    ('MAE',a['model_mae'],b['model_mae']),
    ('MSE',a['model_mse'],b['model_mse']),
    ('保有判定F1',a['presence']['f1'],b['presence']['f1']),
    ('平均一致枚数',a['mean_matched_tiles_per_opponent']['joint'],b['mean_matched_tiles_per_opponent']['joint']),
    ('表示的中率',a['display']['precision'],b['display']['precision']),
    ('保有判定Precision',a['presence']['precision'],b['presence']['precision']),
    ('保有判定Recall',a['presence']['recall'],b['presence']['recall']),
]:
    lines.append(f'{label} / {va:.9f} / {vb:.9f} / {vb-va:+.9f}')
lines += ['', '結論: 今回の1seedの固定評価では、新モデルは主指標の平均一致枚数を含む主要指標で既定モデルを下回った。既定モデルは維持する。',
          '入力拡張と少数対局による汎化の難しさは考えられるが、原因はこの比較だけでは特定できない。',
          '検証: 4件の履歴・互換性テスト、両保存モデルでの公開局面推論と枚数制約、SavedModel保存前後の出力一致を確認。']
lines += ['', 'イベント別MAE / 既定 / 新規']
for event,v in a['by_event'].items():
    lines.append(f"{event} / {v['model_mae']:.9f} / {b['by_event'][event]['model_mae']:.9f}")
lines += ['',
    '保有判定は期待枚数0.5以上、表示は整数配分かつ期待枚数0.35以上。',
    '1seed・8評価対局での比較であり、統計的に安定した改善を保証しない。既存評価対局を繰り返し使っている。',
    '対象者の打牌順序と手出し区別を同時に追加しており、それぞれ単独の寄与は分離していない。',
    '既定モデルやUnity/engineの設定は切り替えていない。',
    '新モデルのオンライン入力にはobservation.discard_historyを追加する必要がある。',
    '形式は4席の配列、各配列に打牌順の符号付き牌ID1〜34。正=手出し、負=ツモ切り。',
    '現在のGUI/engineからの入力ではこの形式への対応は未実装。既存モデルは従来の入力形式で動作する。',
    '', '再学習コマンド（同名の保存先が存在しない場合）:',
    'python pifw_moderu_seisei.py train --name '+NEW+' --features discard_sequence --include-achievement-day --epochs 12 --reference-model '+BASE,
    '', '比較コマンド:', ' '.join(command),
]
(OUT/'comparison_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
print('Report: '+str(OUT/'comparison_report.txt'))
