"""Write a reviewable result and inference recipe without reselecting on test labels."""
from pathlib import Path
from datetime import datetime
import hashlib,json,os,time
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,s):
    with (OUT/n).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(n,d):write(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def pct(m):return f"{100*m['value']:.3f}%"

def main():
    done=read('completion.json');audit=read('integrity.json');r=read('results.json');protocol=read('protocol.json');selection=read('model_selection.json')
    assert done['complete'] and audit['complete'] and done['results_sha256']==sha(OUT/'results.json')
    # The original run was interrupted overnight; report both actual wall time and active work.
    resume_request_start=datetime.fromisoformat('2026-12-16T01:32:50+00:00').timestamp()
    resumed_elapsed=time.time()-resume_request_start
    elapsed=done['prior_active_seconds']+resumed_elapsed
    wall_elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp()
    assert resumed_elapsed<3600 and elapsed<3600
    best=max(r['models'],key=lambda k:r['models'][k]['matches']['value']);best_nll=min(r['models'],key=lambda k:r['models'][k]['nll']['value'])
    labels={'cnn':'従来CNN（固定）','calibration':'CNN＋確率補正のみ','independent':'CNN＋毎回独立128候補','sequential':'CNN＋逐次候補更新128'}
    positive=[];negative=[]
    lines=['CNN＋逐次候補更新128・検証結果の要点（2026-12-15）','',
        f"3seed平均の一致枚数最多は{labels[best]}、確率誤差NLL最小は{labels[best_nll]}。以下はすべて今回の同一の未使用最終100対局での比較。",'',
        '方式 | 平均一致枚数 [対局単位95%区間] | 一致割合 | NLL [95%区間] | 全手牌完全一致率 | 枚数超過']
    for mode,m in r['models'].items():lines.append(f"{labels[mode]} | {fmt(m['matches'])} | {pct(m['match_fraction'])} | {fmt(m['nll'])} | {pct(m['complete_hand_accuracy'])} | {m['over_size_count']}")
    lines+=['','一致枚数は相手1人あたりの予測と実手牌で共通する枚数。一致割合はその枚数/実際の伏せ牌枚数。NLLは各牌種0〜4枚の確率誤差で小さいほどよい。',
        '主対比は逐次−独立候補、逐次−確率補正、逐次−CNN。3比較を考慮した同時95%区間で判断。10000回の対応付き対局ブートストラップで、同じ対局の局面をまとめて再標本化し、同じ標本で全方式・seedを比較する。',
        'seed平均は確率アンサンブルではない。独立最終評価対局数は100で、3seedを300対局とは数えない。区間は今回実行した3seedと候補乱数に条件付き。']
    for key,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];judgement='改善を確認' if lo>0 else '低下を確認' if hi<0 else '改善・低下は未確定'
        if lo>0:positive.append(key)
        if hi<0:negative.append(key)
        lines.append(f"{key}: {m['value']:+.5f}枚、通常95%区間={m['ci95']}、同時95%区間={m['simultaneous95']}。{judgement}。seed別={m['per_seed_values']}")
    lines+=['','今回の判断と次の検証候補',
        '逐次更新版のCNN比は-0.00267枚、3比較同時95%区間[-0.00691,+0.00149]。独立候補比も-0.00042枚で、逐次引き継ぎによる改善は確認できなかった。有意な悪化も確認できていない。',
        '確率補正のみの平均一致枚数が最大、独立候補のNLLが最小だったが、ごく小さい差であり、最終評価を使った重みの選び直しや現行モデルの変更は行わない。',
        '逐次候補の融合率平均は約2.1%で、学習結果は元CNNを大きく残した。最終100対局×3seedでは支持全滅による全再生成2547回、局開始3198回。全再生成は過去から維持していた候補を失うため、候補の質と履歴維持に改善余地がある。ただしこれだけで精度差の原因を特定したとは言えない。',
        '次に検証するなら、候補手牌から観測された手出し・ツモ切り・副露が選ばれる尤度を小型モデルで学び、公開制約を保ちながら候補を部分的に入れ替える提案器を比較する。候補の破綻と無情報化を減らせるかを先に確かめる。改善量は未検証。',
        '現状は元CNNを研究の比較基準として保持し、この逐次版への切替を推す根拠は得られていない。']
    lines+=['','比較条件',
        f"学習100独立対局・3200局面、開発100独立対局・3200局面は従来CNNと同じ。最終100対局・{r['positions']}局面・{r['opponent_hands']}相手手牌は過去使用{audit['excluded_prior_games']}対局のIDとXML内容を除外。",
        '全方式で履歴2000対局モデルとCNN3seedを固定。追加する3方式はいずれも9パラメータ・同一学習局面・同一seed別順序・最大25周・batch128・AdamW0.0005・CE＋KL0.05で学習。',
        '元CNN4253パラメータは過去に同じ100対局で学習済み。CNN固定対照は追加学習0、新方式は9パラメータを追加学習するため総学習履歴は完全には同じでない。その差を確率補正のみの対照で切り分ける。',
        '新方式の合計4262パラメータのうち学習可能なのは9。過去の履歴2000モデル本体はこの数から除外。過去の2000対局の学習時間も今回の追加学習時間には含めない。',
        '追加確率補正のみと独立候補と逐次候補は同じ9パラメータと学習条件。候補を用いる2方式は同じ128組・同じCNNによる提案・同じ融合器で、履歴を引き継ぐかを変える。',
        '全方式で0〜4枚確率、公開伏せ牌枚数と同じ予測枚数、牌種最大4枚、3人間の共有残枚数、最大期待一致枚数の整数配分を共通化。表示は相手の伏せ牌枚数を超えず、確率のある34牌種をそのまま全表示する方式ではない。',
        '内部の候補手牌も全300対局キャッシュで物理制約を検査。最終の表示用整数配分は全方式共通で、必ずしも128候補の1つそのものを選ぶ方式ではない。','',
        '逐次更新の内容',
        '128組それぞれで相手3人分の候補手牌を同時に保持。自分の初期手牌、公開イベント、過去から現在までのCNN予測を使用し、相手の実手牌・非公開ツモ・未来情報は入力しない。',
        'ツモ切りでは伏せ牌を維持し、手出しでは推定ツモを加えて捨てた牌を除く。副露時は手から公開された牌を取り除き、暗槓・加槓の直前の非公開ツモは不足牌を満たす条件付き推定を行う。',
        '低い実効候補数では再標本化して16組を再生成、予測ごとに32組を現在CNNから再生成。支持候補が全滅した場合は全128組を再生成する。再生成は多様性維持用の近似で、全候補が過去すべての行動と厳密に整合する事後分布とは主張しない。',
        '候補とCNNの融合率、適合度の温度、0枚を基準とした4個のクラス偏りを計9個学習。融合率が小さい場合は候補側があまり利用されていないと解釈する。']
    for mode in ('calibration','independent','sequential'):lines.append(f"{labels[mode]}: 最終局面での融合率平均={r['models'][mode]['mean_candidate_gate']:.6f}、保存epoch={r['models'][mode]['selected_epochs']}")
    lines+=['','候補の再生成・有効性（3seed合計、同じ公開イベントを3回処理した数）']
    for role,m in r['candidate_diagnostics'].items():
        t=m['totals'];basis='対局ごとの処理秒の合計（中断により並列処理全体の壁時計は不明）' if role=='final' else '並列抽出の壁時計'
        lines.append(f"{role}: 公開イベント{t.get('public_events',0)}、局リセット{t.get('rounds',0)}、予測{t.get('queries',0)}、支持全滅による全再生成{t.get('full_resets',0)}、再標本化{t.get('resamples',0)}、平均ESS={t['mean_ess']:.3f}。{basis}={m['elapsed_seconds']:.2f}秒。")
    lines+=['','巡目別（一致割合）']
    for mode,m in r['models'].items():
        lines.append(labels[mode]+': '+', '.join(f"{k}={pct(m['strata'][k]['match_fraction'])}" for k in ['early1_5','middle6_10','late11_plus','riichi','open']))
    lines+=['異なる局面群の集計であり、同じ1局面で毎回単調に精度が上がることは示さない。0件の完全一致についてブートストラップ区間が[0,0]になる場合も、母集団確率0を確定するものではない。','',
        '保存した逐次モデル',
        f"開発NLLだけで事前選択したseed={selection['chosen']['seed']}。最終結果で別方式や別seedへ選び直していない。",
        f"単一保存モデル: 一致枚数{fmt(r['selected_actual_model']['matches'])}、NLL{fmt(r['selected_actual_model']['nll'])}。モデル情報はmodel_card.json。",'',
        '時間・検証',
        f"追加学習9本の合計{done['training_seconds']:.2f}秒。今回の再開要求から本要点作成まで{resumed_elapsed:.2f}秒。前回開始から最後の保存ファイルまでを前回の実作業時間とした推計を足すと{elapsed:.2f}秒で60分以内。",
        f"前回から今回までの中断を含む実際の経過時間は{wall_elapsed:.2f}秒であり、連続した1時間以内の完了にはならなかった。今回の再開主処理は{done['resume_seconds']:.2f}秒、再学習なし。95対局分のnpzのうち1対局は完了メタデータがなく中断されたファイルだったため、検証済み{done['reused_final_candidate_caches']}対局を引き継ぎ、{done['generated_final_candidate_caches']}対局を作成した。利用制限で停止した時点の学習・選択・評価対象は変更していない。",
        '保存した14予測セットからスコア・層別結果・対局単位区間を独立に再計算。全300候補キャッシュの枚数制約、実行再現、未来CNN入力を変えても過去候補が不変であること、相手の実手牌アクセス禁止、9モデルの重みとエクスポートの一致を検証済み。',
        'GUI/engineと現行モデルは変更していない。役意図・思考時間・将来テンパイ・合法ロンの精度向上や危険表示の有効性は、この手牌比較だけからは主張しない。',
        f"今回を含め過去使用対局は{audit['excluded_prior_games']+100}。次回の最終評価ではすべて除外する。"]
    write('結果の要点.txt','\n'.join(lines)+'\n')
    chosen=selection['chosen'];seed=chosen['seed'];info=read(f'models/sequential/{seed}/complete.json')
    save('model_card.json',dict(display_name='CNN＋逐次候補更新128',config='sequential',seed=seed,epoch=info['best_epoch'],
        fusion_saved_model=str(OUT/'models/sequential'/str(seed)/'saved_model'),weights_sha256=info['weights_sha256'],
        cnn_saved_model=str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(seed)/'saved_model'),cnn_weights_sha256=selection['cnn_weights'][str(seed)],
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),frozen_backbone_weights_sha256=selection['base_weights_sha256'],
        base_temperature=selection['base_temperature'],temperature_applies_to='raw frozen backbone probabilities before CNN only',
        input_pipeline='base public_forward -> one backbone temperature -> prior CNN run.features/full_joint -> frozen CNN -> particles.game_candidates chronological public events -> run.input_features -> Fusion -> common overlap allocation',
        required_fusion_inputs=['cnn_probabilities','public_context','candidate_counts','candidate_scores'],
        public_context=['constant1','opponent last discard ordinal /24','opponent meld count /4','opponent riichi'],
        candidate_score='sum log current CNN count probabilities across 3 opponents and 34 kinds, divided by 3',
        particles=128,refresh_on_resample=16,refresh_on_query=32,full_regeneration_if_no_support=True,approximate_not_exact_bayesian_posterior=True,
        alpha=info['alpha'],gate=info['gate'],count_bias=info['count_bias'],total_parameters_excluding_backbone=4262,trainable_parameters=9,
        new_training_games=100,frozen_cnn_training_games=100,frozen_backbone_training_games=2000,classes=[0,1,2,3,4],
        private_opponent_hand_not_an_input=True,future_observations_not_an_input=True,selection_before_final_labels=True,
        integer_hypothesis='pifw_overlap_allocation.allocate_max_expected_overlap using public concealed sizes and shared remaining counts',
        display_never_exceeds_concealed_size=True,gui_engine_integrated=False,evaluation=r['selected_actual_model']))
    save('delivery.json',dict(complete=True,within_one_hour=True,one_hour_basis='estimated active work excluding interruption',task_elapsed_seconds=elapsed,
        resumed_request_seconds=resumed_elapsed,wall_seconds_since_original_task_start=wall_elapsed,wall_time_within_one_hour=False,
        training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],
        new_models=9,frozen_cnn_models=3,prediction_sets=14,test_games=100,test_positions=r['positions'],opponent_hands=r['opponent_hands'],
        size_limit_violations=0,best_mean_matches=best,best_mean_nll=best_nll,confirmed_positive_contrasts=positive,confirmed_negative_contrasts=negative,
        selected_actual_model=dict(config='sequential',seed=seed,epoch=info['best_epoch']),excluded_prior_games=audit['excluded_prior_games'],next_excluded_games=audit['excluded_prior_games']+100,
        production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:sha(OUT/n) for n in ['run.py','resume.py','particles.py','fusion_model.py','verify.py','results.json','比較結果.txt','結果の要点.txt','integrity.json','model_card.json']}))
    print('Result summary and model card saved:',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
