"""Create an isolated experiment from the completed, frozen factorial runner."""
from pathlib import Path
import os

out=Path(__file__).resolve().parent
old=out.parent/'quick_structure_ablation100'
s=(old/'run.py').read_text()
assert not (out/'run.py').exists(), 'Do not overwrite a running/frozen experiment'
s=s.replace('SEED=2026121301','SEED=2026121304').replace('SEEDS=(2026121301,2026121302,2026121303)','SEEDS=(2026121301,2026121302,2026121303)')
s=s.replace('DEADLINE=datetime(2026,12,13,4,26,tzinfo=timezone.utc).timestamp()',
    'DEADLINE=datetime(2026,12,13,5,7,tzinfo=timezone.utc).timestamp()\nTASK_START=datetime(2026,12,13,4,12,41,tzinfo=timezone.utc).timestamp()')
a=s.index("GROUPS={'P':");b=s.index('\n\ndef status',a)
s=s[:a]+'''GROUPS={'H':list(range(8,12))+[32], 'D':list(range(12,16))+[33],
        'M':list(range(16,20))+[34]}
BITS={'H':1,'D':2,'M':4}
CONFIGS={mask:('none' if mask==0 else ''.join(k for k,b in BITS.items() if mask&b)) for mask in range(8)}
NAMES={'none':'V追加なし・対照','H':'自分の手牌','D':'相手の河','HD':'自分の手牌＋相手の河',
       'M':'相手の副露','HM':'自分の手牌＋相手の副露','DM':'相手の河＋相手の副露','HDM':'V全部入り'}
PRIOR=OUT.parent/'quick_structure_ablation100'


def reference_directories():
    chosen=read(PRIOR/'model_selection.json')['chosen']
    seeds=read(PRIOR/'training_sweeps.json')['executed_seeds']
    v_seed=min(seeds,key=lambda seed:read(PRIOR/'models/V'/str(seed)/'complete.json')['development_nll'])
    return {'previous_full':PREVIOUS/'models/tile_structure',
            'previous_v':PRIOR/'models/V'/str(v_seed),
            'previous_selected':PRIOR/'models'/chosen['config']/str(chosen['seed'])}
''' +s[b:]
s=s.replace("assert len(flat)==36 and sorted(flat)==list(range(36))", "assert len(flat)==15 and sorted(flat)==list(range(8,20))+list(range(32,35))")
s=s.replace("assert np.array_equal(feature_mask('PRV')[40:76],np.ones(36))", "assert feature_mask('HDM')[40:76].sum()==15\n    assert np.all(feature_mask('HDM')[40:48]==0) and np.all(feature_mask('HDM')[60:72]==0) and feature_mask('HDM')[75]==0")
s=s.replace("'PRV'", "'HDM'")
s=s.replace("for name in ('base','previous_full'):", "for name in ('base','previous_full','previous_v','previous_selected'):")
s=s.replace("result['full_vs_none']=contrast({'HDM':1,'none':-1})", "result['full_vs_none']=contrast({'HDM':1,'none':-1})\n    for reference in ('previous_v','previous_selected'):\n        result['vs_'+reference]={c:contrast({c:1,reference:-1},8) for c in NAMES}")
a=s.index('def report(r):');b=s.index('\n\ndef main():',a)
s=s[:a]+'''def report(r):
    def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f},{m['ci95'][1]:.5f}]"
    lines=['V群3要素の全組み合わせ比較（2026-12-13）','',
        'GUI/engineと現行モデルは変更していない。既存履歴2000モデルを凍結し補正部分だけ追加学習。',
        'H=自分の手牌、D=予測対象の相手の河、M=予測対象の相手の副露。各5特徴。',
        '各群は対象牌種と同色の±1・±2の枚数。前回Vの15特徴を重複なく分割。P/R群と潜在64特徴は無効化。',
        '基本40特徴と凍結予測は全構成共通。なし群でも基本入力や元モデルがこれらの公開情報を利用するため、情報源全体を消す試験ではなく追加の局所特徴の効果を測る。',
        '全構成で学習100対局・開発100対局、各3200局面、前回と同一。最終100対局は過去使用分を除外した新規対局。',
        '同一入力140次元、隠れ幅32、4677パラメータ、0〜4枚の5クラス、AdamW0.0005、CE＋KL0.05、batch128、最大25周。',
        '同じseed同士は初期重みと学習順序を一致させた。全構成共通の物理制約付き最大期待一致枚数配分を使用。',
        f"seed={r['seeds']}。新構成は3seedの評価値平均であり、確率を混ぜたアンサンブルではない。",
        '区間は対局単位10000回の対応ブートストラップ。実行seedに条件付けており、未知seedの変動全体は表さない。',
        f"最終評価{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。seed数で件数を水増ししない。",
        '平均一致枚数は相手1人あたり、予測枚数と実枚数の小さい方を34牌種で合計。NLLは牌種ごとの正解枚数への負の対数確率、MAEは期待枚数の絶対誤差。',
        f"学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','base=凍結履歴2000、previous_full=quick_methods100全部入り、previous_v=前回V単独（前回開発NLLでseed選択）、previous_selected=前回事前選択PRV。',
        '過去の評価数値との直接比較はせず、全固定参照を今回と同じ新規最終対局で再評価。',
        '平均限界効果=他の2群の有無4通りについて、その群を追加した差の平均。',
        'drop_from_full=全部入りHDMからその群を除いたときの低下量。正なら追加が有利。',
        '3平均効果と3除去差の計6比較で同時95%区間を計算。']
    for group,effects in r['group_effects'].items():
        for label,m in effects.items():lines.append(f"{group} {label}: {fmt(m)}、6比較同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    for ref in ('previous_full','previous_v','previous_selected'):
        lines+=['',ref+'に対する差（各8比較同時区間）']
        for c,m in r['vs_'+ref].items():lines.append(f"{c}: {fmt(m)}、同時95%区間={m['simultaneous95']}")
    lines+=['','最終正解の展開前に、平均開発NLLで構成、その構成内の開発NLLでseedを選択。',str(r['selected_actual_model']),
        '相手の実手牌は教師・採点のみ。相手のツモ牌と未来情報は予測入力に含まない。役意図・合法ロン・警告矢印は今回の評価対象外。']
    p=OUT/'比較結果.txt';p.write_text('\\n'.join(lines)+'\\n',encoding='utf-8');fsync(p)
''' + s[b:]
s=s.replace("methods.PREVIOUS/'比較結果.txt')", "methods.PREVIOUS/'比較結果.txt',PRIOR/'run.py',PRIOR/'model_selection.json',PRIOR/'completion.json')")
s=s.replace("group_indices=GROUPS,configs=CONFIGS,planned_seeds=SEEDS", "group_indices=GROUPS,configs=CONFIGS,planned_seeds=SEEDS,prior_references={k:str(v) for k,v in reference_directories().items()}")
s=s.replace("production_changes=False))", "production_changes=False,task_start_utc=datetime.fromtimestamp(TASK_START,timezone.utc).isoformat()))")
s=s.replace("base_temperature=read(quick.OLD/'probability_calibration.json')", "reference_weights={k:sha(v/'best.weights.h5') for k,v in reference_directories().items()},\n            base_temperature=read(quick.OLD/'probability_calibration.json')")
a=s.index("        full=tf.saved_model.load(str(PREVIOUS/'models/tile_structure/saved_model'))")
b=s.index('        for key,fn in predictors.items():',a)
s=s[:a]+'''        predictions={'base':data['base']}
        for key,directory in reference_directories().items():
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            predictions[key]=np.concatenate([fn(public_features=tf.constant(test_f['t'][i:i+256]),
                public_log_prior=tf.constant(test_f['prior'][i:i+256]),frozen_probabilities=tf.constant(test_f['base'][i:i+256]))
                ['count_probabilities'].numpy() for i in range(0,len(data['x']),256)])
''' +s[b:]
s=s.replace("within_one_hour=time.time()-START<3600", "within_one_hour=time.time()-TASK_START<3600,task_elapsed_seconds=time.time()-TASK_START")
assert "'PRV'" not in s
for name,text in [('run.py',s)]:
    compile(text,str(out/name),'exec')
    with (out/name).open('w',encoding='utf-8') as f:f.write(text);f.flush();os.fsync(f.fileno())
print('Created',out/'run.py')
