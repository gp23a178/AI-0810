"""Summarize only verified D/E results; distinguish fresh fits from frozen A/B/C."""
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
    recovery=read('resumption.json')
    resumed_elapsed=time.time()-datetime.fromisoformat(recovery['resume_request_start_utc']).timestamp()
    elapsed=done['task_elapsed_seconds']+resumed_elapsed
    wall_elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp()
    assert resumed_elapsed<3600 and elapsed<3600
    verdict={};positive=[];negative=[]
    for k,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];verdict[k]='改善を確認' if lo>0 else '低下を確認' if hi<0 else '改善・低下は未確定'
        if lo>0:positive.append(k)
        if hi<0:negative.append(k)
    best=max('ABCDE',key=lambda c:r['models'][c+'_overlap']['matches']['value'])
    best_nll=min('ABCDE',key=lambda c:r['models'][c+'_overlap']['nll']['value'])
    best_with_cnn=max([*'ABCDE','cnn'],key=lambda c:(r['models'] if c!='cnn' else r['references'])[c+'_overlap']['matches']['value'])
    names=dict(A='局所河追加なし・固定',B='対象牌の河枚数・固定',C='対象牌＋周辺牌・固定',D='牌種共通の履歴重み',E='対象牌に応じた履歴重み',cnn='直近CNN・固定')
    lines=['D・Eを追加したA〜Eの全体比較：結果の要点（2026-12-16）','',
        f"A〜Eの平均一致枚数最多は{best}、NLL最小は{best_nll}。固定CNNを含めた一致枚数最多は{best_with_cnn}。",
        '新規学習はD/E×同じ3seedの6本。A/B/Cの9本、CNN3本、基礎モデルを凍結して同じ新規200対局で再評価した。最終結果で重み・方式を選び直していない。',
        '事前主比較の判定: '+str(verdict),'',
        '方式 | 平均一致枚数 [対局単位95%区間] | 一致割合 | NLL [95%区間] | 全手牌完全一致率 | 枚数超過']
    for c in (*'ABCDE','cnn'):
        m=(r['models'] if c!='cnn' else r['references'])[c+'_overlap']
        lines.append(f"{c} {names[c]} | {fmt(m['matches'])} | {pct(m['match_fraction'])} | {fmt(m['nll'])} | {pct(m['complete_hand_accuracy'])} | {m['over_size_count']}")
    lines+=['','主比較：D−C（共通履歴重み）、E−D（対象牌条件）、E−C（対象牌条件付き構成全体）。同じ200対局をまとめて再標本化する対応対局bootstrap10000回と、3比較同時95%区間。',
        'seed平均は確率アンサンブルではない。独立評価対局数は200で、3seedを600対局と数えない。区間は今回観測したseedに条件付き。']
    for k,m in r['primary_contrasts'].items():lines.append(f"{k}: {m['value']:+.5f}枚、通常95%区間={m['ci95']}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}。{verdict[k]}。")
    lines+=['','今回の解釈']
    if 'shared_history' in positive:lines.append('牌種に共通の時期/手出し・ツモ切り重みを学ぶDは、固定Cより一致枚数を改善した。')
    elif 'shared_history' in negative:lines.append('共通履歴重みDはCより低下した。今回の学習・集約・重み付けの設定での結果である。')
    else:lines.append('共通履歴重みDがCを上回る効果は確認できなかった。')
    if 'query_conditioning' in positive:lines.append('E−Dが正で、対象牌と公開局面に応じて重みを変える効果を確認した。ただし有効自由度の増加も伴うため、純粋に牌種条件だけの効果と断定しない。')
    elif 'query_conditioning' in negative:lines.append('E−Dが負で、対象牌条件を加える今回の方式は低下した。')
    else:lines.append('対象牌条件を付けるEが、共通重みDより良いという差は確認できなかった。')
    if 'query_vs_C' in positive:lines.append('Eの構成全体はCを改善した。E−Dの判定と区別して、どの部分に根拠があるかを述べる。')
    elif 'query_vs_C' in negative:lines.append('Eの構成全体は今回のCより低下した。')
    else:lines.append('Eの構成全体がCを改善したとは確認できなかった。')
    lines+=['重み学習の効果と、既存CNNの最高性能更新を区別する。点推定の順位だけで優位を断定しない。','',
        'D/Eの学習と入力',
        'Cと同じ現在の河5枚数特徴を、直近3打牌/その前3打牌/それ以前×手出し/ツモ切りの6カテゴリで重み付けする。別の枚数特徴を追加せず、一様重みならCの5入力を復元する設計。',
        'Dは全牌種・全相手で共通のカテゴリ重み。Eは予測対象牌について、基礎予測の期待枚数/4・保有確率・数牌番号/9・字牌/端牌・公開立直/副露数を使って重みを変える。',
        '重み=6*softmax(2*tanh(qW))、Wは8×6。Dは定数行のみ有効、Eは8行有効。名目パラメータ数はD/Eで4725、Cは4677。有効自由度はEの方が多い。',
        '履歴は現在までの直近256公開イベント。観測がない牌種は一様割合で現在の河枚数を維持する。履歴側の全公開捨て牌には鳴かれた牌も含み得るため、現在河を復元した完全な牌別履歴ではなく、公開カテゴリ割合を利用する近似。',
        '新D/Eヘッドは同じ初期重みから学習。学習済みCの重みをさらに最適化したモデルではない。履歴パラメータが0ならC形式に一致すること、D/Eの共通ヘッドの初期値がCと一致することを事前に検査。',
        '履歴Transformer2000対局モデルは固定。追加学習/開発は従来と同じ各100独立対局・3200局面。32隠れ幅・CE＋KL0.05・AdamW0.0005・batch128・最大25周・同じseed別局面順序。',
        'A/B/Cも元の学習100対局を使用済みだが、今回は保存済み9重みを再利用し、追加学習時間は0。過去2000対局の学習時間も今回時間に含めない。','',
        'A/B/Cの別対局での再確認（同じ重みの再評価で、新たな再学習ではない）']
    for k,m in r['replication_abc'].items():lines.append(f"{k}: {m['value']:+.5f}枚、2比較同時95%区間={m['simultaneous95']}")
    lines+=['','既存CNNとの差（副次5比較同時区間）']
    for k,m in r['secondary_vs_cnn'].items():lines.append(f"{k}−CNN: {m['value']:+.5f}枚、同時95%区間={m['simultaneous95']}")
    lines+=['','配分比較：全方式で同じ枚数制約、表示省略なし。同じ重みではNLLは変わらない。']
    for c in 'ABCDE':
        a=r['models'][c+'_overlap']['matches'];b=r['models'][c+'_squared']['matches'];m=r['exploratory_decoders'][c]
        lines.append(f"{c}: 期待一致最大化={a['value']:.5f}、二乗誤差配分={b['value']:.5f}、差={m['value']:+.5f}、5比較同時区間={m['simultaneous95']}")
    lines+=['','評価・検証・時間',
        f"最終評価は過去使用{audit['excluded_prior_games']}対局とID/XML内容が重複しない新規200対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。前回200対局は含めない。",
        '各方式で公開伏せ牌枚数と同じ予測枚数・0〜4枚・3人共有残枚数を適用し、確率がある34牌種をすべて所持牌として表示しない。全38配分結果で枚数制約違反0。相手実手牌は教師/採点だけ。',
        '19確率・38配分結果からスコア、0〜4枚混同行列、局面別結果、対局単位区間を再計算。新6モデルと旧9モデルのエクスポート再現、非公開ツモの無影響、履歴カテゴリの独立再構成、一様履歴のC形式復元を検証済み。',
        f"D/Eの追加学習合計{done['training_seconds']:.2f}秒、主処理{done['elapsed_seconds']:.2f}秒。学習と比較集計は前回の開始から{done['task_elapsed_seconds']:.2f}秒で完了していた。今回は再学習なしで独立検査と結果整理を再開。",
        f"今回の再開要求から本要点作成まで{resumed_elapsed:.2f}秒。前回の計算完了時点までを加えた実作業時間の推計は{elapsed:.2f}秒。利用制限による中断を含めた元依頼からの経過は{wall_elapsed:.2f}秒で、連続した1時間以内の報告完了にはならなかった。",
        '計算時間の詳細は比較結果.txt。補正のバッチ償却時間と、3worker競合下の配分時間で、GUIの実応答時間とは扱わない。',
        '完全一致の観測0件に対するbootstrap区間[0,0]も母集団確率0の証明ではない。巡目別の集計は同一局面が単調に正解へ収束することを示さない。',
        'GUI/engine・現行モデル・既存研究のソース/重みは変更していない。役意図・合法ロン・将来テンパイ・実際の勝敗改善は今回の評価対象に追加していない。',
        f"次回の最終評価では今回を含む{audit['excluded_prior_games']+200}対局を除外する。"]
    write('結果の要点.txt','\n'.join(lines)+'\n')
    chosen=selection['chosen'];c=chosen['config'];s=chosen['seed'];info=read(f'models/{c}/{s}/complete.json')
    save('model_card.json',dict(display_name=names[c],config=c,seed=s,epoch=info['best_epoch'],saved_model=str(OUT/'models'/c/str(s)/'saved_model'),
        weights_sha256=info['weights_sha256'],parameters=4725,base_count_head_parameters=4677,history_parameters=48,
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),frozen_backbone_weights_sha256=selection['base_weights_sha256'],
        base_temperature=selection['base_temperature'],temperature_applies_to='raw backbone probabilities before correction exactly once',
        feature_pipeline='public backbone -> temperature -> visible C features + history.fractions(events) + history.query_features -> new head -> allocate_max_expected_overlap',
        public_data_fields=['x','extra','events','base'],saved_model_inputs=['public_features','public_log_prior','frozen_probabilities','history_fractions','query_features'],
        history_categories=protocol['history_categories'],history_kernel=info['history_kernel'],query_rows_active=info['query_rows_active'],
        query_features=['constant','base_expected_count_div4','base_presence','number_rank_div9','honor','terminal','riichi','meld_count_div4'],
        history_rule='six-category public fractions reweight the same current five river counts; unknown fractions uniform; no teacher/future input',
        offsets=[-2,-1,0,1,2],suit_boundaries_respected=True,classes=[0,1,2,3,4],new_training_games=100,frozen_backbone_training_games=2000,
        opponent_true_hand_not_an_input=True,selection_before_final_labels=True,integer_hypothesis='pifw_overlap_allocation.allocate_max_expected_overlap using public sizes and shared remaining',
        display_never_exceeds_concealed_size=True,gui_engine_integrated=False,evaluation=r['selected_actual_model']))
    save('delivery.json',dict(complete=True,within_one_hour=False,wall_time_within_one_hour=False,
        resumed_request_within_one_hour=resumed_elapsed<3600,resumed_request_seconds=resumed_elapsed,
        estimated_active_work_within_one_hour=elapsed<3600,estimated_active_work_seconds=elapsed,
        task_elapsed_seconds=wall_elapsed,one_hour_basis='original wall time exceeds one hour due to interruption; resumed and estimated active times are separate',
        additional_training_on_resume=False,training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],
        trained_models=6,frozen_abc_models=9,probability_sets=19,decoded_prediction_sets=38,test_games=200,test_positions=r['positions'],opponent_hands=r['opponent_hands'],
        primary_verdicts=verdict,confirmed_positive_contrasts=positive,confirmed_negative_contrasts=negative,best_A_to_E_matches=best,best_A_to_E_nll=best_nll,best_matches_including_cnn=best_with_cnn,
        selected_actual_model=dict(config=c,seed=s,epoch=info['best_epoch']),excluded_prior_games=audit['excluded_prior_games'],next_excluded_games=audit['excluded_prior_games']+200,
        size_limit_violations=0,production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:sha(OUT/n) for n in ['run.py','head.py','history.py','analysis.py','verify.py','summarize.py','resumption.json','results.json','比較結果.txt','結果の要点.txt','integrity.json','model_card.json']}))
    print('D/E whole-comparison summary saved:',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
