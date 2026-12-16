"""Write interpretation only after fixed-model final evaluation and verification."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,time
import numpy as np

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,s):
    with (OUT/name).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(name,obj):write(name,json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def diff(m):return f"{m['value']:+.5f}、95%区間 [{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}]、8比較同時95%区間 [{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}]"

def main():
    done=read('completion.json');verified=read('integrity.json');r=read('results.json');protocol=read('protocol.json')
    assert done['complete'] and verified['complete']
    assert done['report_sha256']==digest(OUT/'比較結果.txt') and done['results_sha256']==digest(OUT/'results.json')
    elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp()
    assert elapsed<3600,'Result preparation exceeded user time budget'
    labels={'H':'自分の手牌','D':'相手の河','M':'相手の副露'}
    selection=read('test_selection.json');excluded=len(selection['excluded_ids'])
    best_match=max(r['models'],key=lambda k:r['models'][k]['matches']['value'])
    best_nll=min(r['models'],key=lambda k:r['models'][k]['nll']['value'])
    assert verified['test_positions']==r['positions']
    with np.load(OUT/'predictions/previous_v.npz') as a,np.load(OUT/'predictions/HDM_2026121301.npz') as b:
        repeated_v_identical=bool(np.array_equal(a['p'],b['p']) and np.array_equal(a['hands'],b['hands']))
    lines=['V群を自分の手牌・相手の河・相手の副露に分けた比較（2026-12-13）','',
        '【結論】',
        '今回の上積みを支えた主な要素は「相手の河」の局所枚数特徴だった。他2群の有無を平均して+0.01730枚、6比較同時95%区間[+0.00345,+0.03136]。',
        '自分の手牌・相手の副露の追加効果は区間が0を含み、今回の条件では確定できなかった。これらの情報源自体が不要という結論ではない。',
        '今回の全部入りHDMは3seed平均で一致枚数とNLLが最良。ただし前回固定V単独や前回事前選択PRVを上回ったとは確認できなかった。','',
        '【条件と時間】',
        f"3要素の有無による8構成×{len(r['seeds'])}seed、{len(r['fits'])}モデルを作成した。GUI/engineと現行モデルは変更していない。",
        '既存の履歴Transformer2000対局モデルを凍結し、補正部分を同じ100対局・3200局面で追加学習。開発100対局・3200局面も前回と同じ。',
        f"最終評価は過去使用{excluded}対局とID・XML内容が重複しない新規{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。",
        '1対局最大32局面。対象局面が32未満の対局はその件数を使用し、全モデルを同じ3188局面で比較した。',
        f"学習合計 {done['training_seconds']:.2f}秒、プログラム全体 {done['elapsed_seconds']:.2f}秒。依頼着手からこの要点作成まで {elapsed:.2f}秒。準備と検証を含め1時間以内。",
        '元の2000対局モデルの学習時間は今回の追加学習時間に含まない。プログラム全体にはコード作成・追加検査を含まない。','',
        '【何を切り分けたか】',
        'H: 自分の手牌、D: 予測対象の相手の河、M: 予測対象の相手の副露。各群は対象牌種と同色の±1・±2の枚数の計5特徴。',
        'H/D/Mの15特徴を全組み合わせで比較し、前回のP/R群と潜在64特徴は無効化した。',
        '基本40特徴と凍結元モデルは全構成共通。なし群でも自分の手牌・河・副露に関する元の情報は残る。情報源全体の有無ではなく、局所的な枚数特徴を追加する効果を測る試験である。',
        '全構成: 入力140次元（無効群をマスク）、隠れ幅32、4677パラメータ、0〜4枚の5クラス、AdamW0.0005、CE＋KL0.05、batch128、最大25周、同seedでは初期重みと局面順序を共通化。',
        '確率から表示用手牌への配分は全構成で同じ最大期待一致枚数方式。相手の実手牌は教師・採点のみ。相手ツモ・未来情報を入力しない。','',
        '【同じ最終対局での性能】',
        '新構成の表はseedごとの評価値の平均であり、確率を混ぜるアンサンブルではない。',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for key,m in r['models'].items():lines.append(f"{key} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {[round(v,6) for v in m['per_seed_matches']]}")
    for key,m in r['references'].items():lines.append(f"固定参照 {key} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','平均一致枚数は予測枚数と実枚数で共通する牌の枚数（相手1人あたり）。NLLは正解の0〜4枚に割り当てた確率の誤差で、小さいほど良い。',
        'baseは履歴2000。previous_fullはquick_methods100の全部入り。previous_vは直前研究のV単独（前回開発NLLでseed選択）。previous_selectedは前回事前選択PRV。固定参照は各1モデル。',
        f"今回の3seed平均で一致枚数が最多なのは {best_match}、NLLが最小なのは {best_nll}。順位は評価指標によって異なり得る。",'',
        '【要素の寄与】',
        '平均限界効果は他2群の有無4通りに、その群を追加した一致枚数の差の平均。全部入りでの寄与はHDMから当該群だけ除いたときの低下量。',
        '同じ対局を全構成・seedで対応させた10000回ブートストラップ。3平均効果＋3除去差の計6比較に補正した同時95%区間を使う。']
    positive=[];negative=[]
    for key in labels:
        for name,title in [('average_marginal_effect','平均限界効果'),('drop_from_full','全部入りでの寄与')]:
            m=r['group_effects'][key][name];lo,hi=m['simultaneous95']
            interpretation='正の寄与を確認' if lo>0 else ('負の寄与を確認' if hi<0 else '効果は確定できない')
            if name=='average_marginal_effect':
                if lo>0:positive.append(labels[key])
                elif hi<0:negative.append(labels[key])
            lines.append(f"{key} {labels[key]} {title}: {m['value']:+.5f}枚、同時95%区間 [{lo:+.5f}, {hi:+.5f}]。{interpretation}。seed別 {m['per_seed_values']}")
    lines+=['','平均効果の正の寄与を確認: '+('、'.join(positive) if positive else 'なし'),
        '平均効果の負の寄与を確認: '+('、'.join(negative) if negative else 'なし'),'',
        '【既存モデルとの差】']
    for reference in ('previous_full','previous_v','previous_selected'):
        lines.append(f"一致枚数の平均が最高だった {best_match} と {reference} の差: {diff(r['vs_'+reference][best_match])}")
    lines+=['この最高構成は最終評価を見た探索的順位であり、最終結果を見て運用モデルを選び直していない。',
        '各比較の8構成同時区間は、参照モデルごとに計算している。参照3モデルすべてを跨いだ24比較同時区間ではない。',
        '過去の評価セットの数値と直接比較せず、今回の同じ100対局で再評価した固定参照との差を見る。','',
        '【最終評価前に選択した保存モデル】',str(r['selected_actual_model']),
        '構成は3seedの平均開発NLL、seedは選ばれた構成内の開発NLLで選択。最終評価正解の展開前に固定した。',
        f"保存先: models/{r['selected_actual_model']['config']}/{r['selected_actual_model']['seed']}/saved_model",'',
        f"前回V単独と今回HDMは同じ特徴構成。前回開発NLLで選んだV seed2026121301と、今回のHDM seed2026121301の確率・配分は最終全局面で完全一致した: {repeated_v_identical}。新たな改善モデルとは扱わない。",'',
        '【次の検証候補】',
        '河の局所的な牌の並びと、捨てた時点・手出し/ツモ切りを直接関連付ける補正を優先候補とする。既存入力にも履歴はあるため、その情報が活用しやすい表現に変える追加効果を次の独立評価で測る。',
        '今回、副露群の寄与が小さかったことだけを理由に副露情報を削除しない。元モデルと基本特徴でも既に副露を利用している。','',
        '【検証の範囲】',
        '独立な最終対局は100であり、3seedだから300対局という数え方はしない。区間は観測した3seedに条件付けており、未知の学習seedや学習対局を変える変動全体を表さない。',
        '高段者の四人麻雀・自分が打牌できる局面での短時間探索。役の意図や合法ロン・警告矢印の信頼性は今回検証していない。',
        f"今回の100対局も使用済みとなる。次の最終評価は過去分を含む{excluded+100}対局との重複を除外する。",'',
        '【集計修正と再開】',
        '全モデルの学習・採点後、除去差のseed別集計に旧構成名PRVが1か所残りKeyErrorで停止した。元の凍結run.py・重み・事前選択・正解を開く順番は変更せず、resume_analysis.pyで集計キーをHDMに修正した。保存済み28予測の採点結果から集計のみ再開し、再学習は行っていない。',
        'analysis_recovery.jsonに変更と元エラーを保存。独立のverify.pyで採点・効果・区間を再計算し、3188局面と28予測セットの確認を完了。completion.jsonとstatus.jsonは完了状態。',
        '完了済みなのでrun.pyを再実行しても再学習しない。新しい実験に再利用する場合は元run.pyの旧PRVキーではなく、resume_analysis.pyに記録したHDMの修正を引き継ぐ。','',
        '比較結果.txtとresults.jsonに全seed・全対比、integrity.jsonに入力・分割・保存モデル・区間の検証記録を保存した。']
    write('結果の要点.txt','\n'.join(lines)+'\n')
    save('delivery.json',dict(complete=True,within_one_hour=elapsed<3600,task_elapsed_seconds=elapsed,
        training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],trained_models=len(r['fits']),
        test_games=r['test_games'],excluded_prior_games=excluded,next_excluded_games=excluded+100,
        positive_average_groups=positive,negative_average_groups=negative,best_mean_matches=best_match,best_mean_nll=best_nll,
        old_v_and_matched_new_hdm_identical=repeated_v_identical,aggregation_recovery_completed=True,
        selected_actual_model=r['selected_actual_model'],production_unchanged=True,
        file_sha256={name:digest(OUT/name) for name in ['run.py','results.json','比較結果.txt','結果の要点.txt','integrity.json','resume_analysis.py','analysis_recovery.json']}))
    print('Interpretation saved',round(elapsed,2),'seconds since task start',flush=True)

if __name__=='__main__':main()
