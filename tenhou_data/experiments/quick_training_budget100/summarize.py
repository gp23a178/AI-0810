"""Prepare a readable result after independent verification, without changing selection."""
from pathlib import Path
from datetime import datetime
import json,hashlib,os,time
OUT=Path(__file__).resolve().parent
def read(n):return json.loads((OUT/n).read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,s):
    with (OUT/n).open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
def save(n,d):write(n,json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def fmt(m):return f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
def diff(m):return f"{m['value']:+.5f}枚、95%区間[{m['ci95'][0]:+.5f},{m['ci95'][1]:+.5f}]、同時95%区間[{m['simultaneous95'][0]:+.5f},{m['simultaneous95'][1]:+.5f}]"

def main():
    done=read('completion.json');checked=read('integrity.json');r=read('results.json');protocol=read('protocol.json');selection=read('model_selection.json')
    assert done['complete'] and checked['complete'] and checked['test_positions']==r['positions']
    assert done['results_sha256']==digest(OUT/'results.json') and done['report_sha256']==digest(OUT/'比較結果.txt')
    elapsed=time.time()-datetime.fromisoformat(protocol['task_start_utc']).timestamp();assert elapsed<3600
    best=max(r['models'],key=lambda c:r['models'][c]['matches']['value']);best_nll=min(r['models'],key=lambda c:r['models'][c]['nll']['value'])
    excluded=checked['excluded_prior_games'];positive=[];negative=[]
    for k,m in r['primary_contrasts'].items():
        if m['simultaneous95'][0]>0:positive.append(k)
        elif m['simultaneous95'][1]<0:negative.append(k)
    lines=['河タイミング補正・学習上限25/50/100周と保存基準の比較（2026-12-14）','',
        '【結論】',
        '学習を延ばすことで開発データの数値は改善したが、新規最終対局の一致枚数を改善する効果は確認できなかった。一致枚数で重みを選ぶ方式も、NLL選択より明確に良いとは確認できなかった。',
        '上限100周のNLL選択は、上限25周のNLL選択に対して平均一致枚数-0.00222枚、7比較同時95%区間[-0.00812,+0.00366]。一致枚数選択を使う効果（100周上限）は+0.00076枚、同時95%区間[-0.00122,+0.00271]。いずれも区間が0を含む。',
        'NLLの平均値は25周NLL版0.668669から100周NLL版0.668149へ下がった。確率誤差と表示手牌の一致枚数は区別する。これだけで放銃警告の信頼性が上がったとは扱わない。',
        f"今回の3seed平均で一致枚数が最多なのは {r['models'][best]['name']}（{r['models'][best]['matches']['value']:.5f}枚）、NLLが最小なのは {r['models'][best_nll]['name']}（{r['models'][best_nll]['nll']['value']:.5f}）。",
        '最終評価の順位では重みを選び直していない。運用候補は最終正解を開く前に開発一致枚数で選んだものを記録する。',
        '7比較同時95%区間で正の差を確認した対比: '+(', '.join(positive) if positive else 'なし'),
        '7比較同時95%区間で負の差を確認した対比: '+(', '.join(negative) if negative else 'なし'),'',
        '【条件と時間】',
        '既存の履歴Transformer2000対局モデルは凍結。全構造＋河の打牌時期×手出し/ツモ切りを使う4677パラメータの補正部分だけを学習した。GUI/engineと現行モデルは変更していない。',
        '学習100対局・3200局面、開発100対局・3200局面は前回と同じ。3seedを使い、同じ初期値からの学習経過を25/50/100周上限で共有して比較。6方式×3seedの18候補重みだが、独立した学習は3本であり、18本を別々に学習したものではない。',
        f"最終は過去使用{excluded}対局をID/XML内容で除外した新規100対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。1対局最大32局面で、全方式と固定参照5モデルが同じ局面を使用。",
        f"勾配更新＋開発NLL計算 {done['learning_seconds']:.2f}秒、開発手牌配分 {done['development_allocation_seconds']:.2f}秒、プログラム全体 {done['elapsed_seconds']:.2f}秒。準備・検証・要点作成まで {elapsed:.2f}秒で1時間以内。",
        '勾配更新＋開発NLL計算の秒数は、保存候補を決める開発手牌配分を含まない。プログラム全体にはコード作成・追加検査を含まない。過去の基礎モデルの学習時間は含まない。','',
        '【比較設計】',
        f"両選択基準で同じ予定チェックポイント集合 {protocol['checkpoint_schedule']} を使う。早期終了の最終周も共通候補として追加。各上限を超えた周の重みは使わない。",
        '23周目を含めたのは、前回NLL選択の保存重みが23周目だったseedを対照に残すため。候補集合は最終評価前に固定し、選択基準間で揃えた。',
        'NLL選択は開発NLL最小、その後早い周。一致枚数選択は開発一致枚数最大、同点ならNLL最小、その後早い周。',
        '毎周の開発NLLで改善幅1e-5を判定、2周停滞で学習率を半減。25周以降に12周改善がなければ終了、上限100周。100周上限でも必ず100周学ぶわけではない。',
        '早期終了を待つ猶予とチェックポイント候補の限定は今回の条件として明示。25周までの学習経過は前回モデルとNLLが一致することを検証した。',
        '入力140・隠れ幅32・0〜4枚5クラス・4677パラメータ・CE＋KL0.05・AdamW0.0005・batch128・局面順序・共通の物理制約付き最大期待一致枚数配分を維持。',
        '相手の実手牌は教師・採点のみ。予測入力は公開情報・自分の手牌・凍結予測で、隠れたツモ牌や未来の情報は使わない。','',
        '【同じ最終対局での性能】',
        '表は3seedの評価値平均であり、確率を平均するアンサンブルではない。固定参照は各1モデル。',
        '方式 | 平均一致枚数 [95%区間] | NLL [95%区間] | seed別一致枚数 | 選択周']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {[round(x,6) for x in m['per_seed_matches']]} | {m['selected_epochs']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','平均一致枚数は相手1人の予測手牌と実手牌で共通する枚数。NLLは牌種ごとの正解枚数に付けた確率の誤差で、小さいほど良い。',
        'base=履歴2000、previous_river=直前の河タイミング全構造版、previous_selected=それ以前の事前選択PRV、previous_full=以前の全構造、previous_v=V単独。過去の別評価セットの絶対値と直接比較しない。','',
        '【実際の学習周数】']
    for seed,t in r['trajectories'].items():lines.append(f"seed {seed}: {t['epochs']}周、終了理由 {t['stopping_reason']}、比較候補 {[c['epoch'] for c in t['checkpoints']]}")
    lines+=['','【事前固定した7対比】',
        '同じ対局を全方式・全seedで対応させた10000回ブートストラップ。7比較同時95%区間で判断。正なら左が有利。']
    for k,m in r['primary_contrasts'].items():
        lo,hi=m['simultaneous95'];interpretation='正の差を確認' if lo>0 else '負の差を確認' if hi<0 else '差は未確定'
        lines.append(f"{k} {m['comparison']}: {diff(m)}。{interpretation}。seed別 {m['per_seed_values']}")
    lines+=['','【既存固定モデルとの差】']
    for reference in ('previous_river','previous_selected','previous_full','previous_v'):
        lines.append(f"一致枚数平均が最高の{best} 対 {reference}: {diff(r['vs_'+reference][best])}")
    lines+=['各参照ごとに6方式の比較を補正。固定参照4モデルを跨いだ24比較全体の同時区間ではない。','',
        '直前の固定モデルは今回の評価で5.90146枚。事前選択した新候補は5.89844枚で、差-0.00302枚の95%区間[-0.01385,+0.00792]が0を含む。既存モデルを置き換える明確な根拠は得られなかった。','',
        '【最終正解を開く前に選択した保存モデル】',str(r['selected_actual_model']),
        '方式は3seed平均開発一致枚数、seedは開発一致枚数で選択。NLL等で同点処理を行い、最終評価結果を見て選び直していない。',
        f"保存先 models/{selection['chosen']['config']}/{selection['chosen']['seed']}/saved_model",'',
        '【限界と引き継ぎ】',
        '最終評価の独立単位は100対局。3seedを300対局とは数えない。信頼区間は実行した3seedに条件付けており、未知のseedや別の学習対局による変動全体を表すものではない。',
        '開発100対局を繰り返し選択に使うため開発データへの適応はあり得るが、今回の最終対局は選択に使っていない。',
        '開発値が良くなって最終一致枚数が伸びなかった原因は、開発への適応、評価対局の構成差、標本のばらつき等が考えられ、今回だけで過学習と断定しない。',
        'CNN補正は今回の次段階候補であり、今回は学習上限と保存基準の切り分けを行った。役意図・合法ロン・警告矢印は今回未検証。',
        f"今回の最終100対局も使用済み。次の独立最終評価は合計{excluded+100}対局をID/XML内容で除外する。",'',
        'run.pyは完了済みなら再学習しない。軌跡と開発配分はtrajectories、選択重みはmodels、全対比はresults.json/比較結果.txt、検証はintegrity.json/verify.pyに保存。']
    write('結果の要点.txt','\n'.join(lines)+'\n')
    chosen=selection['chosen'];info=r['fits'][f"{chosen['config']}_{chosen['seed']}"];directory=OUT/'models'/chosen['config']/str(chosen['seed'])
    criterion_name='NLL' if info['criterion']=='nll' else '一致枚数'
    card=dict(display_name=f"河タイミング補正100対局・{criterion_name}選択・上限{info['cap']}周",config=chosen['config'],seed=chosen['seed'],selected_epoch=info['selected_epoch'],
        saved_model=str(directory/'saved_model'),weights_sha256=digest(directory/'best.weights.h5'),
        frozen_backbone=str(OUT.parent/'history_joint2000/models/history_joint/saved_model'),frozen_backbone_weights_sha256=selection['base_weights_sha256'],
        base_temperature=selection['base_temperature'],temperature_applies_to='raw backbone probabilities before residual correction only',
        feature_builder='run.features(public_data); same full_joint encoding as quick_river_timing100',
        public_data_fields=['x','extra','events','base'],opponent_true_hand_not_an_input=True,classes=[0,1,2,3,4],parameters=4677,
        additional_training_games=100,frozen_backbone_training_games=2000,selection_before_final_labels=True,
        evaluation=r['selected_actual_model'],clear_hand_match_improvement_confirmed=False,gui_engine_integrated=False)
    save('model_card.json',card)
    save('delivery.json',dict(complete=True,within_one_hour=elapsed<3600,task_elapsed_seconds=elapsed,
        learning_seconds=done['learning_seconds'],development_allocation_seconds=done['development_allocation_seconds'],execution_seconds=done['elapsed_seconds'],
        training_trajectories=3,selected_weight_sets=18,evaluated_prediction_sets=23,test_games=100,test_positions=r['positions'],
        trajectory_epochs={s:t['epochs'] for s,t in r['trajectories'].items()},best_mean_matches=best,best_mean_nll=best_nll,
        confirmed_positive_contrasts=positive,confirmed_negative_contrasts=negative,selected_actual_model=r['selected_actual_model'],
        excluded_prior_games=excluded,next_excluded_games=excluded+100,production_unchanged=True,previous_studies_unchanged=True,
        file_sha256={n:digest(OUT/n) for n in ['run.py','results.json','比較結果.txt','結果の要点.txt','integrity.json','model_card.json']}))
    print('Interpretation saved',round(elapsed,2),'seconds since task start')

if __name__=='__main__':main()
