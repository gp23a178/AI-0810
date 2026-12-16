"""Interpret the verified CNN experiment without choosing again on final labels."""
from pathlib import Path
from datetime import datetime
import os,time,json,hashlib
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,s):
    with (OUT/n).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(n,d):write(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def percent(m):return '-' if m['value'] is None else f"{100*m['value']:.3f}%"
def delta(m):return f"{m['value']:+.5f}枚、95%区間[{m['ci95'][0]:+.5f},{m['ci95'][1]:+.5f}]、同時95%区間[{m['simultaneous95'][0]:+.5f},{m['simultaneous95'][1]:+.5f}]"

def main():
    done=read('completion.json');checked=read('integrity.json');r=read('results.json');protocol=read('protocol.json');selection=read('model_selection.json')
    assert done['complete'] and checked['complete'] and checked['test_positions']==r['positions']
    assert done['results_sha256']==digest(OUT/'results.json') and done['report_sha256']==digest(OUT/'比較結果.txt')
    elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp();assert elapsed<3600
    best=max(r['models'],key=lambda c:r['models'][c]['matches']['value']);best_nll=min(r['models'],key=lambda c:r['models'][c]['nll']['value'])
    positive=[];negative=[]
    for key,m in r['primary_contrasts'].items():
        if m['simultaneous95'][0]>0:positive.append(key)
        elif m['simultaneous95'][1]<0:negative.append(key)
    excluded=checked['excluded_prior_games']
    lines=['同色牌連携CNN補正100・比較結果の要点（2026-12-15）','',
        '【結論】',
        '新3構成の3seed平均ではCNNが一致枚数5.93317枚、NLL0.661874で最良。隣牌経路なしの同規模対照との差は+0.00452枚で3seedとも正だったが、3比較同時95%区間[-0.00246,+0.01116]は0を含み、改善未確定。',
        '従来32幅対照との差+0.00441枚の同時95%区間[-0.00582,+0.01497]も0を含む。既存の固定研究モデルに対しても明確な優位は確認できなかった。最終結果で重みを選び直していない。',
        '新3構成の全手牌完全一致はいずれも観測0件。CNNの一致割合は序盤45.104%、中盤51.326%、終盤54.150%で、終盤にほぼ全牌が当たる段階には届いていない。各群は異なる局面の集計。',
        '枚数制約は全14予測セットで超過0件。内部の確率分布を列挙して当たった扱いにはせず、制約を満たす手牌を共通条件で採点している。','',
        '【表示枚数について】',
        'プレイヤー向け予測牌列は相手の伏せ牌枚数を超えない。内部の34牌種×0〜4枚確率を、そのまま34牌種すべての所持を示す牌列とは扱わない。',
        '今回の比較は、全方式とも公開された伏せ牌枚数と等しい整数仮手牌を使い、表示閾値で省略しない。上限以下という要求を満たす比較条件として、予測枚数を揃えている。',
        f"新規100対局・{r['positions']}局面・{r['opponent_hands']}相手手牌、全14予測セットで枚数超過は0件。3人間の共有残枚数と牌種ごとの0〜4枚制約も検証済み。",'',
        '【実施内容と時間】',
        '既存履歴Transformer2000対局モデルを凍結。前回と同じ学習100対局・開発100対局、各3200局面を使用し、3構成×3seedの9補正モデルを作成。',
        f"最終100対局は過去使用{excluded}対局とID・XML内容が重複しない新規対局。固定参照5モデルも全く同じ局面で再評価。",
        f"学習合計{done['training_seconds']:.2f}秒、プログラム全体{done['elapsed_seconds']:.2f}秒、準備・検証・要点作成まで{elapsed:.2f}秒で1時間以内。",
        '学習合計は各fit内の学習と開発NLL確認の時間。プログラム全体はコード作成・追加検査を含まない。元の2000対局モデルの過去の学習時間は今回分に含まない。GUI/engineと既存モデルは変更なし。','',
        '【変更した構造】',
        'dense32: 従来と同じ32幅1層の全結合補正、4677パラメータ。',
        'pointwise24: 24幅2層＋5位置depthwise層を持つ4253パラメータの対照。周辺への経路を無効化し、各牌種内の計算だけ行う。',
        'rank_cnn24: 対照と同じ4253パラメータで、同色の±1/±2の牌種間で情報交換する。色の境界、字牌間、別の相手席間では混ぜない。',
        '24モデル同士は同じ初期重み。中心1・周辺0で始め、CNN側だけ周辺の重みを学ぶ。総パラメータ数は同じだが、周辺の有効自由度はCNNに増える。',
        '入力は全構造＋河の時期×手出し/ツモ切りの140次元で共通。0〜4枚5クラス、隠れた実手牌は教師/採点だけ。CE＋KL0.05、AdamW0.0005、batch128、最大25周、同じseed別初期化/局面順序と配分方法。',
        '今回の変更は局所的な牌種間の情報交換に限定。候補分布の逐次更新、思考時間、危険度/未来テンパイの新規学習は今回未実装。','',
        '【性能】',
        '新構成は3seedの評価値平均で、確率平均アンサンブルではない。固定参照は各1モデル。',
        '方式 | パラメータ数 | 平均一致枚数 [95%区間] | NLL [95%区間] | 一致割合 | 全手牌完全一致率 | 枚数超過 | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {m['parameters']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {percent(m['match_fraction'])} | {percent(m['complete_hand_accuracy'])} | {m['over_size_count']} | {[round(x,6) for x in m['per_seed_matches']]}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | - | {fmt(m['matches'])} | {fmt(m['nll'])} | {percent(m['match_fraction'])} | {percent(m['complete_hand_accuracy'])} | {m['over_size_count']}")
    lines+=['','一致枚数は相手1人あたりの予測と実枚数で共通する枚数。一致割合は一致枚数/実際の伏せ牌枚数で、0枚の正解を含めた34クラス正答率とは違う。NLLは0〜4枚の確率誤差で小さいほど良い。',
        'base=履歴2000、previous_river=前回河タイミング全結合、previous_budget=前回の学習上限/一致枚数事前選択、previous_selected=以前の事前選択PRV、previous_full=以前の全構造。',
        f"新構成の平均一致枚数最高は{r['models'][best]['name']}、NLL最小は{r['models'][best_nll]['name']}。",'',
        '【CNNの効果】',
        '対局内の依存を保った10000回対応ブートストラップ。3つの事前主対比を考慮した同時95%区間。実行した3seedに条件付けた区間で、未知のseedの全変動は表さない。']
    for key,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];judgement='正の差を確認' if lo>0 else '負の差を確認' if hi<0 else '差は未確定'
        lines.append(f"{key} {m['comparison']}: {delta(m)}。{judgement}。seed別={m['per_seed_values']}")
    lines+=['CNNが同規模対照を上回ることと、以前の最良固定モデルを上回ることは区別する。32幅対照との比較には層数・パラメータ数の差もある。','',
        '【巡目・局面別】',
        '巡目は相手の記録された打牌番号に基づく。局面群が異なる集計であり、1局ごと毎回必ず精度が上がる証拠ではない。']
    for c,m in r['models'].items():
        for name,g in m['strata'].items():lines.append(f"{c} {name}: 対象{g['hands']}人、一致{fmt(g['matches'])}枚、一致割合{percent(g['match_fraction'])}、完全一致{percent(g['complete_hand_accuracy'])}")
    lines+=['全手牌完全一致は稀な事象で、事例数が少ない場合は推定が不安定。観測0件の群でbootstrap区間が0幅になっても、母集団の確率が0と確定したことを意味しない。','',
        '【既存固定モデルとの差】']
    for ref in ('previous_river','previous_budget','previous_selected','previous_full'):
        lines.append(f"CNN3seed平均 対 {ref}: {delta(r['vs_'+ref]['rank_cnn24'])}")
    lines+=['各参照ごとに3方式の比較を補正し、参照4つを跨いだ12比較全体の同時区間ではない。過去の別評価セットの絶対値と直接比較しない。','',
        '【最終評価前に選択した保存重み】',str({k:v for k,v in r['selected_actual_model'].items() if k!='strata'}),
        '3seed平均開発NLLで構成、その構成内の開発NLLでseedを選択。最終正解を展開する前に固定し、最終成績で選び直していない。',
        f"保存先: models/{selection['chosen']['config']}/{selection['chosen']['seed']}/saved_model",'',
        '【次への引き継ぎ】',
        '0〜4枚の確率分布は内部表現であり、34牌種すべてを実際に持つという予測ではない。画面向けの予測牌は枚数制約付き配分で取り出す。今回GUIへの取り込み自体は行っていない。',
        '思考時間の新規計測や危険度/テンパイまでの時間の性能は今回検証していない。手牌精度の理論上限や終盤のほぼ完全な的中を保証する結果でもない。',
        '高段者の四人麻雀・追加学習100対局・最大25周での短時間探索。選手自体を完全分離した評価ではなく、別の学習量やモデル設定で同じ順位になる保証はない。',
        f"今回の最終100対局も使用済み。次の独立最終評価では合計{excluded+100}対局をID/XML内容で除外する。",'',
        '比較結果.txt/results.jsonに全対比と区間、integrity.json/verify.pyに分割・表示枚数・層別・モデル出力の検証、model_selection.jsonに事前選択を保存。']
    write('結果の要点.txt','\n'.join(lines)+'\n')
    chosen=selection['chosen'];info=r['fits'][f"{chosen['config']}_{chosen['seed']}"];directory=OUT/'models'/chosen['config']/str(chosen['seed'])
    display_name='河タイミング・同色牌連携CNN100' if chosen['config']=='rank_cnn24' else r['models'][chosen['config']]['name']+'100'
    save('model_card.json',dict(display_name=display_name,config=chosen['config'],seed=chosen['seed'],epoch=info['best_epoch'],parameters=info['parameters'],
        saved_model=str(directory/'saved_model'),weights_sha256=digest(directory/'best.weights.h5'),architecture_source_sha256=digest(OUT/'rank_models.py'),
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),frozen_backbone_weights_sha256=selection['base_weights_sha256'],
        base_temperature=selection['base_temperature'],temperature_applies_to='raw frozen backbone probabilities before residual correction only',
        feature_builder='run.features(public_data); full_joint encoding unchanged from quick_river_timing100',public_data_fields=['x','extra','events','base'],
        opponent_true_hand_not_an_input=True,classes=[0,1,2,3,4],additional_training_games=100,frozen_backbone_training_games=2000,
        integer_hypothesis='pifw_overlap_allocation.allocate_max_expected_overlap; use public concealed sizes and shared remaining limits',
        display_never_exceeds_concealed_size=True,no_display_threshold_used_in_comparison=True,
        selection_before_final_labels=True,evaluation=r['selected_actual_model'],gui_engine_integrated=False))
    save('delivery.json',dict(complete=True,within_one_hour=elapsed<3600,task_elapsed_seconds=elapsed,training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],
        trained_models=9,prediction_sets=14,seeds=r['seeds'],test_games=100,test_positions=r['positions'],opponent_hands=r['opponent_hands'],
        size_limit_violations=0,best_mean_matches=best,best_mean_nll=best_nll,confirmed_positive_contrasts=positive,confirmed_negative_contrasts=negative,
        selected_actual_model=dict(config=chosen['config'],seed=chosen['seed'],epoch=info['best_epoch']),excluded_prior_games=excluded,next_excluded_games=excluded+100,
        production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:digest(OUT/n) for n in ['run.py','rank_models.py','results.json','比較結果.txt','結果の要点.txt','integrity.json','model_card.json']}))
    print('Interpretation saved',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
