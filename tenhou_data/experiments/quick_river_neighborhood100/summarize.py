"""Interpret A/B/C's predeclared effects; preserve development-only model selection."""
from pathlib import Path
from datetime import datetime
import os,json,time,hashlib
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,s):
    with (OUT/n).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(n,d):write(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def pct(m):return '-' if m['value'] is None else f"{100*m['value']:.3f}%"

def main():
    done=read('completion.json');audit=read('integrity.json');r=read('results.json');protocol=read('protocol.json');selection=read('model_selection.json')
    assert done['complete'] and audit['complete'] and done['results_sha256']==sha(OUT/'results.json') and done['report_sha256']==sha(OUT/'比較結果.txt')
    elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp();assert elapsed<3600
    verdict={};positive=[];negative=[]
    for key,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];verdict[key]='改善を確認' if lo>0 else '低下を確認' if hi<0 else '改善・低下は未確定'
        if lo>0:positive.append(key)
        if hi<0:negative.append(key)
    best=max('ABC',key=lambda c:r['models'][c+'_overlap']['matches']['value'])
    best_nll=min('ABC',key=lambda c:r['models'][c+'_overlap']['nll']['value'])
    best_including_cnn=max(['A','B','C','cnn'],key=lambda c:(r['models'] if c!='cnn' else r['references'])[c+'_overlap']['matches']['value'])
    lines=['A・B・Cの9本比較：結果の要点（2026-12-16）','',
        'A=局所河追加なし、B=予測対象牌の河枚数だけ追加、C=B＋同色±1/±2の河枚数を追加。3構成×同じ3seedで9モデルを学習した。',
        f"A/B/Cの3seed平均で一致枚数最多は{best}、NLL最小は{best_nll}。直近固定CNNも含めた一致枚数最多は{best_including_cnn}。",
        '事前主比較の判定: '+str(verdict),'',
        '方式（期待一致最大化配分） | 平均一致枚数 [対局単位95%区間] | 一致割合 | NLL [95%区間] | 完全一致率 | 枚数超過']
    for c in ('A','B','C','cnn'):
        m=(r['models'] if c!='cnn' else r['references'])[c+'_overlap']
        lines.append(f"{c} | {fmt(m['matches'])} | {pct(m['match_fraction'])} | {fmt(m['nll'])} | {pct(m['complete_hand_accuracy'])} | {m['over_size_count']}")
    lines+=['','主比較は周辺C−B、対象牌そのものB−A、Cにおける配分差の3つ。10000回の対応付き対局bootstrapと3比較同時95%区間を使う。seed平均は確率アンサンブルではない。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key}: {m['value']:+.5f}枚、通常95%区間={m['ci95']}、3比較同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}。{verdict[key]}。")
    if 'neighbors' in positive:
        lines.append('周辺4牌の河枚数は、対象牌そのものの河枚数を与えた対照よりも一致枚数を改善した。今回の条件では、河の局所関係を明示することを研究の主要な正の結果として扱える。')
    elif 'neighbors' in negative:
        lines.append('周辺4牌を追加すると今回の条件では低下した。以前のD5個一括追加の正の効果を、周辺4牌の効果と同一視できない。')
    else:
        lines.append('周辺4牌だけの追加効果は確認できなかった。以前のD5個一括の正の効果を、周辺4牌が有効であるという結論へ置き換えない。')
    if 'center' in positive:lines.append('対象牌そのものの河枚数を明示する追加効果が確認できた。')
    if 'decoder' in positive:lines.append('伏せ牌枚数・残枚数・表示条件を完全に揃えても、期待一致枚数を目的にした配分が、期待枚数への二乗誤差最小化配分を上回った。分布自体の改善とは区別する。')
    lines+=['','配分の比較（同じ保存確率を使用。旧方式に対応する二乗誤差配分にも同じ枚数制約・表示省略なしを適用）',
        '構成 | 期待一致最大化 | 二乗誤差配分 | 点推定の差']
    for c in 'ABC':
        a=r['models'][c+'_overlap']['matches'];b=r['models'][c+'_squared']['matches']
        lines.append(f"{c} | {fmt(a)} | {fmt(b)} | {a['value']-b['value']:+.5f}")
    lines+=['同じ重みのNLLは両配分で同じ。実手牌を配分の入力に使っていない。モデル期待値を最大化することは、母集団で必ず最良になる保証ではない。','',
        '直近固定CNNとの副次比較（A/B/Cの3比較同時区間。主比較とは別）']
    for c,m in r['secondary_vs_cnn'].items():lines.append(f"{c}−CNN: {m['value']:+.5f}枚、同時95%区間={m['simultaneous95']}")
    lines+=['C−Bで正の差が出ることと、直近CNNの最高性能を更新することを区別する。今回の最終評価で重みや方式を選び直していない。','',
        '評価条件',
        f"学習・開発は前回と同じ各100独立対局・3200局面。最終評価は過去使用{audit['excluded_prior_games']}対局をID/XML内容で除外した新規200対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。",
        '履歴Transformer2000対局モデルを凍結し、小型補正だけを追加学習。100対局だけでゼロから作ったモデルではない。140入力幅、32隠れ幅、4677パラメータ、CE＋KL0.05、AdamW0.0005、batch128、最大25周を統一。',
        '同じseedではA/B/Cの初期重みと局面順序が同じ。追加特徴欄の有効数はA=0/B=1/C=5で、共通40特徴を含む有効入力数は40/41/45。名目パラメータ数は同じでも有効入力の自由度は異なる。',
        '対象牌は1特徴、周辺は4特徴で色境界を越えず字牌には近傍を作らない。基礎モデルと共通入力にも既に河情報があり、河を全く使わないモデルとの比較ではない。',
        '0〜4枚の5クラス分布を保持し、表示用整数手牌は公開伏せ牌枚数と同じ枚数に配分する。34牌種の可能性をすべて所持牌として表示しない。',
        '全26評価セットで枚数超過0件、牌種最大4枚・3人共有残枚数制約を満たす。相手の実手牌は教師/採点だけ。相手の非公開ツモは入力から隠している。',
        '独立最終対局数は200。3seedで600対局に水増しせず、同じ対局の局面をまとめて再標本化した区間。区間は観測seedに条件付き。','',
        '巡目別（一致割合）']
    for c in ('A','B','C','cnn'):
        m=(r['models'] if c!='cnn' else r['references'])[c+'_overlap']
        lines.append(c+': '+', '.join(f"{k}={pct(m['strata'][k]['match_fraction'])}" for k in ['early1_5','middle6_10','late11_plus','riichi','open']))
    lines+=['異なる局面群の集計であり、同じ局面が進むたび単調に当たることを示さない。完全一致0件に対するbootstrap区間[0,0]は母集団確率0を確定するものではない。',
        '0〜4枚別の件数・適合率・再現率、層別区間、計算時間は比較結果.txt/results.jsonに記録。計算時間は補正のバッチ処理と3worker下の配分を別記し、実GUI応答時間とは扱わない。','',
        '選択・時間・検証',
        f"Cの開発NLLだけでseed={selection['chosen']['seed']}を最終正解展開前に選択。単一C保存重みの一致枚数={fmt(r['selected_actual_model']['matches'])}。",
        f"9本の学習合計{done['training_seconds']:.2f}秒。主処理全体{done['elapsed_seconds']:.2f}秒。コード作成・独立検査・本要点作成まで{elapsed:.2f}秒で60分以内。",
        '保存13確率セット・26配分結果からスコア、混同行列、局面別成績、対応対局区間を再計算。両配分の再実行、初期重み、無効特徴の不変性、エクスポートと保存重みの一致を検証済み。',
        'GUI/engine・現行モデル・過去の研究は変更していない。合法ロン警告・役意図・将来テンパイ・勝敗改善を追加学習/評価した研究ではない。',
        f"次回の独立最終評価では今回を含む{audit['excluded_prior_games']+200}対局を除外する。"]
    write('結果の要点.txt','\n'.join(lines)+'\n')
    s=selection['chosen']['seed'];info=read(f'models/C/{s}/complete.json')
    save('model_card.json',dict(display_name='河の対象牌＋周辺牌補正100',config='C',seed=s,epoch=info['best_epoch'],saved_model=str(OUT/'models/C'/str(s)/'saved_model'),
        weights_sha256=info['weights_sha256'],architecture_source_sha256=sha(OUT/'head.py'),parameters=4677,active_features=45,
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),frozen_backbone_weights_sha256=selection['base_weights_sha256'],
        base_temperature=selection['base_temperature'],temperature_applies_to='raw backbone probabilities before correction, exactly once',
        feature_builder='run.features(public_data) -> quick_visible_ablation100 features; first40 common + target river index73 + neighbor river indices52:56; other extra slots masked',
        public_data_fields=['x','extra','events','base'],saved_model_inputs=['public_features','public_log_prior','frozen_probabilities'],
        river_offsets=[-2,-1,0,1,2],suit_boundaries_respected=True,honors_no_neighbor_features=True,
        classes=[0,1,2,3,4],new_training_games=100,frozen_backbone_training_games=2000,opponent_true_hand_not_an_input=True,
        integer_hypothesis='pifw_overlap_allocation.allocate_max_expected_overlap with public concealed sizes and shared remaining limits',
        selection_before_final_labels=True,display_never_exceeds_concealed_size=True,no_display_threshold=True,gui_engine_integrated=False,evaluation=r['selected_actual_model']))
    save('delivery.json',dict(complete=True,within_one_hour=elapsed<3600,task_elapsed_seconds=elapsed,training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],
        trained_models=9,probability_sets=13,decoded_prediction_sets=26,test_games=200,test_positions=r['positions'],opponent_hands=r['opponent_hands'],
        size_limit_violations=0,best_ABC_mean_matches=best,best_ABC_mean_nll=best_nll,best_mean_matches_including_cnn=best_including_cnn,
        primary_verdicts=verdict,confirmed_positive_contrasts=positive,confirmed_negative_contrasts=negative,
        selected_actual_model=dict(config='C',seed=s,epoch=info['best_epoch']),excluded_prior_games=audit['excluded_prior_games'],next_excluded_games=audit['excluded_prior_games']+200,
        production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:sha(OUT/n) for n in ['run.py','head.py','analysis.py','verify.py','summarize.py','results.json','比較結果.txt','結果の要点.txt','integrity.json','model_card.json']}))
    print('A/B/C interpretation saved:',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
