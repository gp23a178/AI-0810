"""Paired game-level inference and development-only display thresholds."""
import json,os
import numpy as np
import evaluate as e

def total(items):
    if items[0] is None:return None
    if isinstance(items[0],dict):return {k:total([v[k] for v in items]) for k in items[0]}
    if isinstance(items[0],list):return np.asarray(items,dtype=float).sum(0)
    return sum(items)

def div(a,b):return float(a/b) if b else None

def metrics(s):
    a=s['allocation'];p=s['point'];n=s['native'];matrix=np.asarray(a['matrix'])
    counts=[]
    for k in range(5):
        actual=matrix[k].sum();pred=matrix[:,k].sum();correct=matrix[k,k]
        counts.append(dict(count=k,actual=actual,predicted=pred,correct=correct,
            precision=div(correct,pred),recall=div(correct,actual),f1=div(2*correct,actual+pred)))
    result=dict(targets=a['targets'],mean_matched=div(a['matched'],a['targets']),
        actual_mean_size=div(a['actual_tiles'],a['targets']),matched_fraction=div(a['matched'],a['actual_tiles']),
        display_precision=div(a['hits'],a['shown']),display_mean_tiles=div(a['shown'],a['targets']),
        exact_hand_fraction=div(a['exact_hands'],a['targets']),exact_hands=a['exact_hands'],
        mae=div(p['absolute'],p['n']),mse=div(p['squared'],p['n']),
        presence_f1=div(2*p['tp'],2*p['tp']+p['fp']+p['fn']),per_count=counts)
    if n is not None:
        b=np.asarray(s['copy_reliability']);result.update(nll=div(n['nll_sum'],n['n']),brier=div(n['brier_sum'],n['n']),
            assigned_copy_ece=div(np.abs(b[:,1]-b[:,2]).sum(),b[:,0].sum()),
            assigned_copy_predicted_precision=div(b[:,1].sum(),b[:,0].sum()))
    return result

def bootstrap_ratio(numerator,denominator,draws,alpha=.05):
    n=np.asarray(numerator)[draws].sum(1);d=np.asarray(denominator)[draws].sum(1);valid=d>0
    return np.quantile(n[valid]/d[valid],[alpha/2,1-alpha/2]).tolist() if valid.any() else None

def curves(records,cohort,method,key,thresholds,draws):
    raw=[r['groups'][cohort][method][key] for r in records]
    if raw[0] is None:return None
    v=np.asarray(raw);a=v.sum(0);targets=sum(r['groups'][cohort][method]['allocation']['targets'] for r in records)
    result=[]
    for j,t in enumerate(thresholds):
        result.append(dict(threshold=t,shown=a[j,0],hits=a[j,1],precision=div(a[j,1],a[j,0]),
            mean_tiles_per_hand=div(a[j,0],targets),hand_coverage=div(a[j,2],targets),
            contributing_games=int((v[:,j,0]>0).sum()),
            predicted_precision=div(a[j,3],a[j,0]) if v.shape[-1]==4 else None,
            game_bootstrap_reference_95pct=bootstrap_ratio(v[:,j,1],v[:,j,0],draws)))
    return result

def summarize_role(role,protocol):
    directory=e.OUT/role
    assert json.loads((directory/'complete.json').read_text())['complete']
    records=[json.loads(p.read_text()) for p in sorted((directory/'per_game').glob('*.json'))]
    assert len(records)==100 and {r['game_id'] for r in records}==set(protocol['roles'][role])
    assert all(r['config_hash']==protocol['hash'] for r in records)
    rng=np.random.default_rng(20261208);draws=rng.integers(0,len(records),(20000,len(records)))
    groups={}
    for cohort in e.COHORTS:
        summed={n:total([r['groups'][cohort][n] for r in records]) for n in e.METHODS}
        methods={n:metrics(s) for n,s in summed.items()};paired={}
        target=np.array([r['groups'][cohort]['mse39']['allocation']['targets'] for r in records])
        for n in e.LEARNED:
            baseline='prior_joint' if n in ['mse39','mse200'] else 'prior_overlap'
            delta=np.array([r['groups'][cohort][n]['allocation']['matched']-r['groups'][cohort][baseline]['allocation']['matched'] for r in records])
            c=dict(baseline=baseline,mean_delta=div(delta.sum(),target.sum()),
                game_bootstrap_reference_95pct=bootstrap_ratio(delta,target,draws),
                bonferroni12_reference_interval=bootstrap_ratio(delta,target,draws,alpha=.05/12),
                games_improved=int((delta>0).sum()),games_tied=int((delta==0).sum()),games_worse=int((delta<0).sum()))
            if summed[n]['native'] is not None:
                num=[r['groups'][cohort][n]['native']['nll_sum']-r['groups'][cohort][baseline]['native']['nll_sum'] for r in records]
                den=[r['groups'][cohort][n]['native']['n'] for r in records]
                c['nll_delta']=div(sum(num),sum(den));c['nll_delta_reference_95pct']=bootstrap_ratio(num,den,draws)
            paired[n]=c
        display={}
        for n in e.METHODS:
            display[n]=dict(expected_count=curves(records,cohort,n,'expected_curves',e.RAW_THRESHOLDS,draws),
                tail_probability=curves(records,cohort,n,'probability_curves',e.PROB_THRESHOLDS,draws))
        whole={}
        for n,s in summed.items():
            if s['whole_curves'] is None:continue
            rows=[];a=np.asarray(s['whole_curves'])
            for j,t in enumerate(e.WHOLE_THRESHOLDS):
                rows.append(dict(expected_matched_fraction_threshold=t,hand_coverage=div(a[j,0],s['allocation']['targets']),
                    hands=a[j,0],actual_matched_fraction=div(a[j,1],a[j,2]),predicted_matched_fraction=div(a[j,3],a[j,2])))
            whole[n]=rows
        ties={n:(np.asarray(summed[n]['tie_matches'])/summed[n]['allocation']['targets']).tolist() for n in e.BASELINES}
        groups[cohort]=dict(observations=int(target.sum()/3),target_hands=int(target.sum()),
            contributing_games=int((target>0).sum()),metrics=methods,paired_vs_prior=paired,
            display_curves=display,whole_hand_selection=whole,baseline_tie_replicate_mean_matches=ties,
            source_rounds=sum(r['selection']['selected_rounds'][cohort] for r in records))
    result=dict(role=role,games=100,config_hash=protocol['hash'],groups=groups,
        notes=['All comparisons use identical observations within a cohort.',
            'Baseline allocation counts average four equal-optimum tie permutations; they are not extra observations.',
            'Intervals resample games, not individual hands. Players may overlap between games.',
            'Existing untrained evaluation games are reused for post-hoc diagnosis; no new untouched game claim.'])
    e.write(directory/'comparison.json',result);return result

def select_thresholds(development,final,protocol):
    result={}
    for cohort in e.COHORTS:
        out={};dev=development['groups'][cohort]['display_curves'];hold=final['groups'][cohort]['display_curves']
        for n in e.LEARNED:
            kind='expected_count' if n in ['mse39','mse200'] else 'tail_probability';rows=[]
            for target in protocol['display_targets']:
                candidates=[(i,r) for i,r in enumerate(dev[n][kind]) if r['shown']>=100 and r['contributing_games']>=10
                    and r['game_bootstrap_reference_95pct'] is not None and r['game_bootstrap_reference_95pct'][0]>=target]
                if not candidates:rows.append(dict(target_precision=target,threshold=None,reason='No development threshold meets precision/support requirement'));continue
                i,r=max(candidates,key=lambda z:z[1]['shown'])
                rows.append(dict(target_precision=target,threshold=r['threshold'],development=r,final=hold[n][kind][i]))
            out[n]=dict(score_kind=kind,targets=rows)
        result[cohort]=out
    return result

def fmt(x,d=4):return '-' if x is None else f'{x:.{d}f}'

def main():
    protocol=json.loads((e.OUT/'protocol.json').read_text())
    development=summarize_role('development',protocol);final=summarize_role('final',protocol)
    choices=select_thresholds(development,final,protocol);e.write(e.OUT/'display_threshold_validation.json',choices)
    frozen=json.loads((e.OUT/'development_display_cutoffs.json').read_text())
    assert frozen['complete'] and not frozen['final_records_read']
    assert frozen['development_comparison_sha256']==e.sha(e.OUT/'development/comparison.json')
    for cohort,methods in choices.items():
        for n,model in methods.items():
            for current,original in zip(model['targets'],frozen['cutoffs'][cohort][n]['targets']):
                assert current['threshold']==original['threshold'] and current['target_precision']==original['target_precision']
    labels=json.loads((e.SUITE/'final/comparison.json').read_text())['labels']
    labels.update(prior_joint='残枚数だけ・従来joint配分',prior_overlap='残枚数だけ・一致枚数最大化配分')
    lines=['一巡目・残枚数基準と学習モデルの比較','',
        '学習・補正・GUI/engine変更なし。既存の未学習対局200件を再利用した事後診断。',
        '開発100で表示閾値を選び、別の100で検証。両群は過去のモデル比較でも参照済みで、新しい未使用対局ではない。',
        '各家の捨て牌が正確に1枚、副露（暗槓含む）なし、リーチなし。',
        'A: 最初に条件を満たす打牌直後を各局1回、4人の観測視点で評価。全員13枚。',
        'B: その後の最初のツモ直後。ツモした人の視点だけで評価。自分14枚、相手13枚。',
        '基準予測は可視牌を除いた残枚数と既知の手牌枚数だけの超幾何分布。打牌者・手出し傾向などを学習しない。',
        '基準の配分は最適解の同点による偏りを減らすため、牌種/座席を置換した4回の平均。各回の目的値が等しいことを確認。',
        'MSEモデルは基準jointと、分布モデルは基準の一致枚数最大化配分と比較。',
        '従来表示条件は期待枚数0.35以上。確率35%ではない。保有F1は期待枚数0.5以上を使用。',
        '分布モデルの部分表示は、k枚目に対するP(実際の枚数>=k)で選別。0枚の的中を信頼度へ混入させない。',
        '手牌単位の選別スコアは予測一致率の期待値。手牌全体が完全一致する確率ではない。',
        '区間は対局単位bootstrap20,000回による参考値。選手間の重複や1seedの学習ばらつきの限界がある。','']
    for role,data in [('final',final),('development',development)]:
        for cohort,g in data['groups'].items():
            lines += [f'{role} / {cohort}: {g["source_rounds"]}局、{g["observations"]}観測、{g["target_hands"]}人分。',
                '方式 / 平均一致枚数 / 基準差 / 基準差参考95%区間 / 表示的中率 / 平均表示枚数 / MAE / NLL / 全手牌完全一致率']
            for n,m in g['metrics'].items():
                c=g['paired_vs_prior'].get(n,{})
                lines.append(f"{labels[n]} / {fmt(m['mean_matched'])} / {fmt(c.get('mean_delta'))} / {c.get('game_bootstrap_reference_95pct','-')} / {fmt(m['display_precision'])} / {fmt(m['display_mean_tiles'])} / {fmt(m['mae'])} / {fmt(m.get('nll'),6)} / {fmt(m['exact_hand_fraction'],8)}")
            lines+=['基準の同点配分4回の平均一致枚数: '+str(g['baseline_tie_replicate_mean_matches']),'']
    lines+=['開発データだけで選択した表示閾値の検証',
        '50/60/70%は参考の目標的中率。開発100で表示100枚以上・10対局以上、かつ対局bootstrap下限が目標以上の条件を採用。',
        '該当なしは無理に表示しない。最終100の成績は閾値選択へ使用しない。']
    for cohort,models in choices.items():
        for n,m in models.items():
            for row in m['targets']:
                if row['threshold'] is None:
                    lines.append(f"{cohort} / {labels[n]} / 目標{row['target_precision']:.0%}: 採用可能な閾値なし")
                else:
                    r=row['final'];lines.append(f"{cohort} / {labels[n]} / 目標{row['target_precision']:.0%}: 閾値{row['threshold']}, 最終的中率{fmt(r['precision'])}, 参考区間{r['game_bootstrap_reference_95pct']}, 表示{fmt(r['mean_tiles_per_hand'])}枚/人, 表示対象手牌割合{fmt(r['hand_coverage'])}")
    lines+=['','固定閾値による的中率と表示量（最終100、A条件）']
    g=final['groups'][e.COHORTS[0]]
    for n in ['mse39','suit','history_tail','wide']:
        kind='expected_count' if n=='mse39' else 'tail_probability'
        lines.append(labels[n]+' / '+kind)
        for r in g['display_curves'][n][kind]:
            lines.append(f"閾値{r['threshold']}: 的中率{fmt(r['precision'])}, 表示{fmt(r['mean_tiles_per_hand'])}枚/人, 表示対象割合{fmt(r['hand_coverage'])}, 表示総数{r['shown']}, 寄与対局{r['contributing_games']}, 区間{r['game_bootstrap_reference_95pct']}")
    lines+=['','結果の解釈']
    for cohort,g in final['groups'].items():
        current=g['metrics']['mse39'];baseline=g['metrics']['prior_joint']
        best=max(e.LEARNED,key=lambda n:g['metrics'][n]['mean_matched'])
        best_m=g['metrics'][best];paired=g['paired_vs_prior']['mse39']
        lines.append(f"{cohort}: 残枚数基準{baseline['mean_matched']:.6f}枚、現行{current['mean_matched']:.6f}枚、研究最高値{labels[best]} {best_m['mean_matched']:.6f}枚。いずれも相手の手牌13枚に対する評価。")
        lines.append(f"現行の上積みは{paired['mean_delta']:+.6f}枚、対局bootstrap参考95%区間{paired['game_bootstrap_reference_95pct']}。学習による統計的な上積みはある。")
        lines.append(f"ただし現行の表示的中率は{current['display_precision']:.2%}、研究最高値でも{best_m['display_precision']:.2%}。具体的な手牌一式を信頼できる状態とはいえない。")
        if all(m['exact_hands']==0 for m in g['metrics'].values()):
            lines.append('今回の対象では13枚すべてが一致した予測は全方式で0件。全手牌が当たる真の確率が0であると推定した意味ではない。')
        if all(row['threshold'] is None for model in choices[cohort].values() for row in model['targets']):
            lines.append('今回の固定閾値群では、必要な表示件数・寄与対局数を確保し、開発データの参考区間下限が50/60/70%の目標を満たす選別条件は見つからなかった。任意の閾値全ての不可能性を証明したものではない。')
    lines+=['一巡目の通常局面は手牌一式の表示保留が妥当。予測分布の内部計算と、画面で具体的に示す判断を分ける。',
        '現在の期待枚数0.35閾値は、今回の一巡目では全13枚を表示し、情報不足の局面を保留する機能を果たさなかった。',
        '単純に期待枚数の閾値を上げても十分な的中率にはならず、表示量が大きく減った。期待枚数を保有確率と解釈しない。',
        '副露・リーチのある初期局面は対象外。捨て牌が2枚以上になった局面での表示開始条件は今回未評価。通常一巡目以外への一律適用はしない。',
        '予測モデルとGUI/engineには変更を加えていない。']
    p=e.OUT/'comparison_report.txt'
    with p.open('w',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n');f.flush();os.fsync(f.fileno())
    assert e.model_hashes()==protocol['reference_hashes'] and e.research_hashes()==protocol['research_hashes']
    from audit_verify import verify
    verify()
    e.write(e.OUT/'completion.json',dict(complete=True,games=200,cohorts=2,learned_models=12,baselines=2,
        model_fitting=False,gui_engine_changes=False,models_unchanged=True,config_hash=protocol['hash'],
        report_sha256=e.sha(p),summary_source_sha256=e.sha(__file__),test_count=7,
        verification_sha256=e.sha(e.OUT/'verification.json')))
    print('First-turn audit complete, both cohorts and threshold validation',flush=True)

if __name__=='__main__':main()
