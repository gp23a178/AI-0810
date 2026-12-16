from pathlib import Path
import os
OUT=Path(__file__).resolve().parent
s=(OUT.parent/'quick_rank_cnn100/run.py').read_text();a=s.index('def analyze(');b=s.index('\ndef report(',a)
analysis=s[a:b].replace("values['dense32']", "values['cnn']")
analysis=analysis.replace("r['elapsed_seconds']=time.time()-START;", """r['candidate_diagnostics']={}
    from collections import Counter
    for role in ('training','development','final'):
        meta=read(OUT/f'{role}_candidate_index.json');totals=Counter()
        for g in meta['games']:
            for stats in g['filter_stats']:totals.update(stats)
        totals=dict(totals);totals['mean_ess']=totals.get('ess_sum',0)/max(totals.get('ess_events',0),1)
        r['candidate_diagnostics'][role]=dict(elapsed_seconds=meta['elapsed_seconds'],totals=totals)
    ctx=public_context(data)
    for mode in TRAINED:
        r['models'][mode]['mean_candidate_gate']=float(np.mean([np.clip(np.einsum('noc,c->no',ctx,fits[f'{mode}_{s}']['gate']),0,1).mean() for s in SEEDS]))
    r['elapsed_seconds']=time.time()-START;""")
report=r'''
def report(r):
    def fmt(m):return '-' if m['value'] is None else f"{m['value']:.5f} [{m['ci95'][0]:.5f}, {m['ci95'][1]:.5f}]"
    lines=['CNN＋候補手牌の逐次更新128・比較（2026-12-15）','',
        '学習済みCNN3seedと基礎履歴2000モデルは全方式で共通に固定。追加部分を前回と同じ学習100対局/開発100対局、各3200局面で学習。',
        '元CNNは既に同じ100対局・最大25周で学習済み。追加補正は各3方式とも9パラメータ・最大25周・AdamW0.0005・batch128・CE＋KL0.05で一致。固定CNN自体は追加学習なし。',
        '直接のCNN比較には追加補正の学習も含まれるため、追加確率補正のみと毎回独立候補の対照を置き、逐次履歴を引き継ぐ効果を切り分ける。',
        '全方式で同じCNN入力・対象局面・0〜4枚確率・共有残枚数/伏せ牌枚数制約・最大期待一致枚数配分。表示閾値で枚数を隠さず、伏せ牌枚数を超える予測は許さない。',
        '逐次候補は各seed128組、3人の仮手牌を同時に持つ。相手の非公開ツモ牌は積分または推定し、実際のツモ内容を入力しない。',
        'ツモ切りでは伏せ牌を保ち、手出しでは推定ツモを加えて既存牌を取り除く。チー/ポン/明槓は公開催牌を取り除き、暗槓/加槓は不足分を満たす推定ツモを条件付きで扱う。局切替でリセット。',
        '候補の実効数が64未満なら再標本化し16組を過去CNNに基づき再生成。予測時は32組を現在CNNに基づき再生成し96組の履歴を残す。支持候補が0なら全再生成。',
        '再生成は近似であり、全候補が過去の全行動に厳密に整合する事後分布とは主張しない。現在の公開物理制約は常に守り、全再生成等の回数を記録する。',
        '候補はCNN期待枚数を使って制約内で提案し、現在CNNによる適合度の温度と候補/元CNNの融合率、4クラス補正を計9パラメータで学習する。独立候補も同じ128組と同じ融合器。',
        f"未使用最終{r['test_games']}対局・{r['positions']}局面・{r['opponent_hands']}相手手牌。最終正解は選択固定後に展開。",
        '新方式の数値は3seedの評価値平均、確率アンサンブルではない。独立な最終対局数は100であり、seed数で水増ししない。',
        '区間は同じ対局を全方式/seedで対応させた10000回ブートストラップで、観測seedに条件付けた区間。',
        f"追加学習合計{sum(v['training_seconds'] for v in r['fits'].values()):.2f}秒。実行開始から集計{r['elapsed_seconds']:.2f}秒（コード作成・追加検査を除く）。",'',
        '方式 | 合計パラメータ数（基礎2000除外） | 平均一致枚数 [95%区間] | NLL [95%区間] | 一致割合 | 完全一致率 | 枚数超過 | seed別一致枚数']
    for c,m in r['models'].items():lines.append(f"{c} {m['name']} | {m['parameters']} | {fmt(m['matches'])} | {fmt(m['nll'])} | {fmt(m['match_fraction'])} | {fmt(m['complete_hand_accuracy'])} | {m['over_size_count']} | {m['per_seed_matches']}")
    for c,m in r['references'].items():lines.append(f"固定参照 {c} | - | {fmt(m['matches'])} | {fmt(m['nll'])}")
    lines+=['','事前主対比は逐次−独立、逐次−追加補正のみ、逐次−固定CNNの3つ。3比較同時95%区間を使う。']
    for key,m in r['primary_contrasts'].items():lines.append(f"{key}: {fmt(m)}、同時95%区間={m['simultaneous95']}、seed別={m['per_seed_values']}")
    lines+=['','再生成/実効候補数（3seed合計）']
    for role,m in r['candidate_diagnostics'].items():lines.append(role+': '+str(m))
    lines+=['','学習した候補融合率の最終局面平均']
    for mode in TRAINED:lines.append(mode+': '+str(r['models'][mode]['mean_candidate_gate']))
    lines+=['','巡目別・局面別（集団の比較であり1局面ごとの単調改善を意味しない）']
    for c,m in r['models'].items():
        for name,g in m['strata'].items():lines.append(f"{c} {name}: hands={g['hands']}, matches={fmt(g['matches'])}, fraction={fmt(g['match_fraction'])}, exact={fmt(g['complete_hand_accuracy'])}")
    lines+=['','逐次モデルのseedは最終正解を開く前に開発NLLだけで選択。最終結果で他のモデルに選び直さない。',str({k:v for k,v in r['selected_actual_model'].items() if k!='strata'}),
        '相手の実手牌は教師/採点だけ。候補生成は公開イベント、観測者の自分の初期手牌、公開サイズ/残枚数、過去から現在までのCNN予測だけを使う。',
        'GUI/engine・既存モデルは変更なし。思考時間・役意図・将来テンパイ/合法ロンの追加学習は今回未実装。完全一致は稀で、0件のbootstrap区間0幅は母集団0確定を意味しない。']
    p=OUT/'比較結果.txt';p.write_text('\n'.join(lines)+'\n',encoding='utf-8');fsync(p)

'''
path=OUT/'run.py';text=path.read_text();assert 'def analyze(' not in text
text=text.replace('def main():',analysis+report+'\ndef main():',1)
compile(text,str(path),'exec')
with path.open('w',encoding='utf-8') as f:f.write(text);f.flush();os.fsync(f.fileno())
print('Analysis and report prepared')
