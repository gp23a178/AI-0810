"""Interpret a completed, independently verified public-history experiment."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,os,time

OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,s):
    with (OUT/name).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(name,d):write(name,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def delta(m,family=True):
    s=f"{m['value']:+.5f}枚、95%区間[{m['ci95'][0]:+.5f}, {m['ci95'][1]:+.5f}]"
    if family:s+=f"、同時95%区間[{m['simultaneous95'][0]:+.5f}, {m['simultaneous95'][1]:+.5f}]"
    return s

def main():
    done=read('completion.json');checked=read('integrity.json');r=read('results.json');protocol=read('protocol.json')
    assert done['complete'] and checked['complete'] and checked['test_positions']==r['positions']
    assert done['results_sha256']==digest(OUT/'results.json') and done['report_sha256']==digest(OUT/'比較結果.txt')
    elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp();assert elapsed<3600
    names={c:m['name'] for c,m in r['models'].items()}
    primary_names=dict(history_coverage='公開打牌履歴を追加する効果',time='打牌時期で分ける効果',
        type='手出し／ツモ切りで分ける効果',interaction='時期と種別を直接組み合わせる効果',
        linked_total='河モデルに時期×種別を追加する全効果',linked_full='既存全構造に時期×種別を追加する効果')
    best=max(names,key=lambda c:r['models'][c]['matches']['value'])
    best_nll=min(names,key=lambda c:r['models'][c]['nll']['value'])
    excluded=checked['excluded_prior_games'];confirmed=[];worse=[]
    lines=['河周辺×打牌時期×手出し／ツモ切りの比較（2026-12-13）','',
        '【結論】',
        '今回の最良候補は「河タイミング連動100・全構造版」（full_joint）。3seed平均の一致枚数5.93175枚、NLL0.66171で新構成中ともに最良。最終評価前に選んだ具体的な重みはseed2026121301、一致枚数5.93242枚。',
        '同条件で再学習した全構造対照との差は+0.00949枚。3seedとも改善方向だったが、6比較同時95%区間[-0.00156,+0.02051]が0を含み、明確な改善は未確認。既存固定モデルに対しても優位を確定できなかった。',
        '時期×種別の直接集計が、時期・種別の別々集計より良いという結果も得られなかった。今回の学習量では、組み合わせれば確実に良くなるとは結論しない。','',
        '【実施内容】',
        '8構成を各3種類の乱数seedで学習し、24モデルを作成した。既存の履歴Transformer2000対局モデルは凍結し、補正部分だけ同じ100対局・3200局面で追加学習。開発100対局・3200局面も前回と同じ。',
        f"最終評価は過去使用{excluded}対局とID/XML内容が重複しない新規100対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。1対局最大32局面。全モデルと固定参照5モデルを同じ局面で比較。",
        f"学習合計{done['training_seconds']:.2f}秒、プログラム全体{done['elapsed_seconds']:.2f}秒、依頼着手から準備・検証・要点作成まで{elapsed:.2f}秒。1時間以内。",
        'プログラム全体はコード作成・追加検査を含まない。過去の基礎モデルの学習時間は今回の追加学習に含まない。GUI/engineと現行モデルは変更していない。','',
        '【新しい特徴】',
        '対象牌種と同色の±1・±2について、相手が捨てた公開牌を集計。字牌は同じ牌種だけを扱う。',
        '時期は、その相手の捨て牌の1〜6/7〜12/13枚目以降と、直近3打牌/その前3打牌/それ以前。時刻や実時間ではない。',
        '種別は手出し／ツモ切りの2通り。赤牌flagを手出し／ツモ切りと混同しない。',
        'timeは時期別30特徴、typeは種別10特徴、additiveは両者を別々に集計した40特徴、jointは時期×種別の60特徴。',
        '履歴は従来の直近256公開イベントを使用。鳴かれて現在の河から消えた捨て牌も履歴に残るため、その追加自体をhistory_staticの5特徴で対照にした。',
        '基本40特徴と元モデルの予測は共通。河系6構成は河周辺5特徴、full系2構成は全構造36特徴を使う。元の潜在64入力枠に新特徴を入れ、全モデル140入力・4677パラメータに揃えた。',
        '隠れ幅32、0〜4枚5クラス、AdamW0.0005、CE＋KL0.05、batch128、最大25周。同じseedでは初期値と局面順序も同じ。共通の制約付き最大期待一致枚数配分で採点。',
        '相手の実手牌は教師・答え合わせのみ。新特徴には公開済み打牌だけを使う。既存モデルにも履歴は入っており、今回は情報を使いやすく表現する追加効果を測る。','',
        '【同一最終対局での性能】',
        '新構成は3seedの評価値平均であり、確率を平均したアンサンブルではない。固定参照は各1モデル。',
        '構成 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {[round(v,6) for v in m['per_seed_matches']]}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','平均一致枚数は相手1人あたり予測枚数と実枚数で共通する枚数、NLLは正解の0〜4枚への確率の誤差で、小さいほど良い。',
        'base=履歴2000、previous_full=以前の全構造、previous_selected=事前選択PRV、previous_v=前回V単独、previous_d=前回河単独（前回開発NLLでseed選択）。',
        f"3seed平均の一致枚数最高は{names[best]}、NLL最小は{names[best_nll]}。最終評価の順位を見て重みを選び直していない。",'',
        '【事前に固定した6対比】',
        '同じ対局を全構成・全seedで対応させて10000回ブートストラップ。6対比を考慮した同時95%区間を主に判断する。正なら左の構成が有利。']
    for key,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];conclusion='正の寄与を確認' if lo>0 else '負の寄与を確認' if hi<0 else '今回の条件では効果未確定'
        if lo>0:confirmed.append(key)
        elif hi<0:worse.append(key)
        lines.append(f"{primary_names[key]} {m['comparison']}: {delta(m)}。{conclusion}。seed別={m['per_seed_values']}")
    lines+=['','【解釈】']
    for key in ('history_coverage','time','type','interaction','linked_total','linked_full'):
        m=r['primary_contrasts'][key];lo,hi=m['simultaneous95']
        if lo>0:text='一致枚数の改善を確認できた。'
        elif hi<0:text='一致枚数の低下を確認した。'
        else:text='一致枚数が改善するとも低下するとも確定できなかった。'
        lines.append(primary_names[key]+'は、'+text)
    lines+=['確率誤差NLLと配分後の一致枚数は別の指標であり、NLLの低下だけで表示手牌の改善とは扱わない。','',
        '【既存モデルに対する上積み】']
    for ref in ('previous_selected','previous_v','previous_d','previous_full'):
        m=r['vs_'+ref][best]
        lines.append(f"一致枚数平均最高の{best} 対 {ref}: {delta(m)}")
    lines+=['各参照に対する区間は8構成の比較を補正。参照4モデルを跨いだ32比較全体の同時区間ではない。過去の別の評価セットの絶対値と直接比較しない。','',
        '【最終評価前に選択した保存モデル】',str(r['selected_actual_model']),
        '3seed平均開発NLLで構成を選び、その構成の開発NLL最小seedを選択。最終正解を開く前に固定。',
        f"保存先: models/{r['selected_actual_model']['config']}/{r['selected_actual_model']['seed']}/saved_model",'',
        '【限界と引き継ぎ】',
        '100最終対局の対局内依存を考慮した区間。3seedを300対局と数えない。区間は実行した3seedに条件付けたもので、未知のseedや別の学習対局による変動全体を表すものではない。',
        '高段者四人麻雀、自分の打牌可能局面、追加学習100対局・最大25周という条件の結果。直近256件より前の打牌は新特徴に含まない。',
        '役意図、合法ロン確率、警告矢印の信頼性は今回の評価対象外。GUI/engineには未実装。',
        f"今回の最終100対局も使用済み。次の独立最終評価は合計{excluded+100}対局をID/XML内容で除外する。",'',
        '全seed・区間は比較結果.txt/results.json、モデル選択はmodel_selection.json、公開入力・物理制約・集計・保存モデルの検証はintegrity.json/verify.pyに記録。']
    write('結果の要点.txt','\n'.join(lines)+'\n')
    selection=read('model_selection.json');chosen=selection['chosen']
    directory=OUT/'models'/chosen['config']/str(chosen['seed'])
    save('model_card.json',dict(display_name='河タイミング連動100・全構造版',config=chosen['config'],seed=chosen['seed'],
        saved_model=str(directory/'saved_model'),weights_sha256=digest(directory/'best.weights.h5'),
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),
        frozen_backbone_weights_sha256=selection['base_weights_sha256'],base_temperature=selection['base_temperature'],
        temperature_applies_to='raw frozen backbone probabilities before residual correction; do not apply again to final probabilities',
        feature_builder='run.shared_features(public_data), then run.features(shared, full_joint)',
        public_data_fields=['x','extra','events','base'],opponent_true_hand_not_an_input=True,
        input_shape=[None,3,34,140],classes=[0,1,2,3,4],allocation='pifw_overlap_allocation.allocate_max_expected_overlap',
        selected_before_final_labels=True,additional_training_games=100,frozen_backbone_training_games=2000,
        final_evaluation=r['selected_actual_model'],clear_improvement_confirmed=False,
        integrated_into_gui_or_engine=False))
    save('delivery.json',dict(complete=True,within_one_hour=elapsed<3600,task_elapsed_seconds=elapsed,
        trained_models=done['trained_models'],evaluated_prediction_sets=5+done['trained_models'],seeds=r['seeds'],
        training_seconds=done['training_seconds'],execution_seconds=done['elapsed_seconds'],test_games=100,test_positions=r['positions'],
        excluded_prior_games=excluded,next_excluded_games=excluded+100,best_mean_matches=best,best_mean_nll=best_nll,
        confirmed_positive_contrasts=confirmed,confirmed_negative_contrasts=worse,selected_actual_model=r['selected_actual_model'],
        production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:digest(OUT/n) for n in ['run.py','history_features.py','比較結果.txt','results.json','結果の要点.txt','integrity.json','model_card.json']}))
    print('Interpretation saved',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
