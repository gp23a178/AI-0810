"""Summarize every predetermined recipe, including negative results and rare counts."""
import importlib.util,json,os
import numpy as np
from features import ROOT,OUT,save,sha
from prepare import CANDIDATES,model_hashes
spec=importlib.util.spec_from_file_location('archive_summary',ROOT/'tenhou_data/experiments/archive_holdout_100/summarize.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
LABELS={n:r['label'] for n,r in CANDIDATES.items()}
LABELS.update(ensemble='既存200/500・等重み確率平均',previous500='従来最良・基本500＋補正100',
    previous200='基本200＋補正100',mse200='200対局MSE',mse39='現行39対局MSE')
ORDER=['mse39','mse200','previous200','previous500']+list(CANDIDATES)+['ensemble']

def summarize(role):
    directory=OUT/role;config=json.loads((directory/'evaluation_config.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((directory/'per_game').glob('*.json'))]
    assert len(records)==len({r['game_id'] for r in records})==100
    games=json.loads((OUT/'datasets.json').read_text())[role]
    assert {g['game_id'] for g in games}=={r['game_id'] for r in records}
    assert all(r['config_hash']==config['hash'] and len(set(r['evaluation_case_indices']))==128 for r in records)
    allocations=helper.sum_stats([r['allocated'] for r in records])
    points=helper.sum_stats([r['point'] for r in records]);native=helper.sum_stats([r['native'] for r in records])
    assert set(allocations)==set(ORDER)
    for name,groups in allocations.items():
        assert groups['all']['targets']==38400 and np.asarray(groups['all']['matrix']).sum()==1305600
        for split in [('river_0_5','river_6_11','river_12_plus'),('closed','open'),('riichi','not_riichi')]:
            np.testing.assert_array_equal(sum(groups[k]['matrix'] for k in split),groups['all']['matrix'])
    positions=sum(r['positions'] for r in records)
    for s in native.values():assert s['n']==positions*12*34 and np.asarray(s['matrix']).sum()==s['n']
    rng=np.random.default_rng(42);samples=rng.integers(0,100,(20000,100))
    source={g['game_id']:g['source_player'] for g in games};sources=sorted(set(source.values()))
    source_index=np.array([sources.index(source[r['game_id']]) for r in records])
    cluster_samples=rng.integers(0,len(sources),(20000,len(sources)))
    comparisons={}
    research=list(CANDIDATES)+['ensemble']
    for baseline in ['control','previous500']:
        comparisons[baseline]={}
        for name in research:
            if name==baseline:continue
            comparisons[baseline][name]={}
            for group in allocations[name]:
                num=np.array([r['allocated'][name][group]['matched']-r['allocated'][baseline][group]['matched'] for r in records])
                den=np.array([r['allocated'][name][group]['targets'] for r in records])
                d=den[samples].sum(1);valid=d>0;draw=num[samples].sum(1)[valid]/d[valid]
                delta=num[den>0]/den[den>0]
                c=dict(mean_delta=float(num.sum()/max(1,den.sum())),game_bootstrap_reference_95pct=np.quantile(draw,[.025,.975]),
                    games_improved=int((delta>0).sum()),games_tied=int((delta==0).sum()),games_worse=int((delta<0).sum()))
                if group=='all':
                    ns=np.bincount(source_index,weights=num);ds=np.bincount(source_index,weights=den)
                    c['source_player_cluster_reference_95pct']=np.quantile(ns[cluster_samples].sum(1)/ds[cluster_samples].sum(1),[.025,.975])
                    if baseline=='control':
                        c['bonferroni7_bootstrap_reference_interval']=np.quantile(draw,[.025/7,1-.025/7])
                comparisons[baseline][name][group]=c
    result=helper.plain(dict(role=role,games=100,positions=positions,allocation_cases=12800,labels=LABELS,
        allocation_metrics={n:{g:helper.alloc_summary(s) for g,s in groups.items()} for n,groups in allocations.items()},
        point_metrics={n:{g:helper.point_summary(s) for g,s in groups.items()} for n,groups in points.items()},
        native_probability_metrics={n:helper.native_summary(s) for n,s in native.items()},paired_comparisons=comparisons,
        primary_comparison='history_tail minus control; fixed before fitting',research_model_hashes=config['research_model_hashes']))
    save(directory/'comparison.json',result);return result

def main():
    selected=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selected['reference_hashes']
    final,development=summarize('final'),summarize('development')
    lines=['500対局・精度改善候補6種類＋履歴/累積確率の組合せ','',
        '全モデルは研究専用。GUI/engine・本番推論コード・既定モデルの切替は行っていない。',
        '基本500、独立補正100は全候補で同じ。前回最終100を開発用に、新たな未使用100を最終確認用として学習前に固定。',
        '基本学習: seed42、12epoch、batch128、Adam0.001。分布モデルは一致枚数最大化配分。MSEの2参照モデルは従来のjoint配分を使う。共通の評価局面・物理枚数制約・表示閾値0.35・保有判定0.5で比較。',
        '対照も同じ実験処理で再学習し、入力435次元のうち従来390次元だけを使用。各候補の学習変数は共有しない。',
        '対照と各候補は独立ネットワークの損失を足して同時に更新。単独学習と対照の勾配が一致することをテストした。',
        '実行単位steps_per_execution=32。batch128の更新回数は全候補で同じ。メモリ制約のため読込済み配列の先読み/ファイルキャッシュを抑制。評価は1プロセスずつ実施。',
        '基本学習のepoch3以降と補正はCPU intra-op1/inter-op7。epoch2の保存状態を引き継ぎ、同じ重みの予測値・損失・勾配が元の2/4設定と一致することを確認。XLAは不採用。',
        '履歴要約: 最後の手出し牌34one-hotと11個の公開経過特徴。局切替で状態をリセット。相手の伏せ牌を履歴入力に使用しない。',
        '累積確率補助: 5クラスCE＋0.2×4閾値(1枚以上〜4枚)の平均BCE。累積確率は同じ5クラス分布から算出。',
        '容量/正則化: 128/64、Dropout0.10、L2=0.0003。対照は64/32、Dropout0.15、L2=0.001。',
        '希少・多様性: 基本500の教師だけから異なる手牌状態の文脈を抽出し、各batchの最大16件を差し替え。最大枚数2/3/4の3群から等確率抽選。局面を増やしたと見せず、更新件数は維持。',
        '色入替: 萬/筒/索の6通りからサンプルごとに抽選し、手牌・河・副露・ドラ・残り枚数・履歴と正解を一貫変換。更新件数は6倍にしない。',
        '確率平均: 既存の基本200＋補正100と基本500＋補正100を固定0.5/0.5で平均。追加学習や評価での重み調整は行わない。',
        '新規学習7モデルは固定NNに対し、同じ独立100対局で同じ196パラメータの局面条件付き補正を12epoch学習する。確率平均には追加の補正学習を行わない。',
        '主比較は事前に指定した「履歴＋累積確率補助 − 再学習対照」。他の候補順位は探索的。7候補の対照比較には参考Bonferroni区間も記録。',
        '学習は1seed。対局/対象者bootstrapは相関が残る参考値であり、学習乱数のばらつきを含まない。選手を完全分離した評価でもない。','']
    for result,title in [(final,'新しい未使用100対局・最終確認'),(development,'前回最終100対局・開発比較')]:
        lines += [title,f"全{result['positions']:,}局面、配分は共通128観測/対局・計12800観測。",
            '方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / MAE / MSE / 保有F1 / NLL']
        for name in ORDER:
            a=result['allocation_metrics'][name]['all'];p=result['point_metrics'][name]['all']
            nll=result['native_probability_metrics'].get(name,{}).get('nll')
            lines.append(f"{LABELS[name]} / {a['mean_matched']:.9f} / {a['display_precision']:.9f} / {a['display_mean_tiles']:.6f} / {p['mae']:.9f} / {p['mse']:.9f} / {p['presence_f1']:.9f} / "+(f'{nll:.9f}' if nll is not None else '-'))
        lines+=['', '各候補 − 再学習対照: 差 / 対局bootstrap参考95%区間 / 7候補Bonferroni参考区間 / 改善・同点・悪化']
        for name in list(CANDIDATES)[1:]+['ensemble']:
            c=result['paired_comparisons']['control'][name]['all']
            lines.append(f"{LABELS[name]} / {c['mean_delta']:+.9f} / {c['game_bootstrap_reference_95pct']} / {c['bonferroni7_bootstrap_reference_interval']} / {c['games_improved']},{c['games_tied']},{c['games_worse']}")
        lines+=['', '枚数別配分: 方式 / 枚数 / 正解数 / 予想数 / 完全一致数 / precision / recall']
        for name in ['previous500']+list(CANDIDATES)+['ensemble']:
            for c in result['allocation_metrics'][name]['all']['exact_count']['per_count']:
                lines.append(f"{LABELS[name]} / {c['count']} / {c['actual']} / {c['predicted']} / {c['correct']} / {c['precision']:.9f} / {c['recall']:.9f}")
        lines+=['']
    ranking=sorted(list(CANDIDATES)+['ensemble'],key=lambda n:final['allocation_metrics'][n]['all']['mean_matched'],reverse=True)
    proposed=list(CANDIDATES)[1:]+['ensemble']
    score=lambda n:final['allocation_metrics'][n]['all']['mean_matched']
    best=max(proposed,key=score);overall=max(ORDER,key=score)
    primary=final['paired_comparisons']['control']['history_tail']['all']
    low,high=primary['game_bootstrap_reference_95pct']
    primary_result='正の範囲' if low>0 else '負の範囲' if high<0 else '0を含む範囲'
    best_nll=min(final['native_probability_metrics'],key=lambda n:final['native_probability_metrics'][n]['nll'])
    lines+=['解釈',
        f"全12方式の一致枚数最高は{LABELS[overall]}: {score(overall):.9f}枚。新候補7方式の最高は{LABELS[best]}: {score(best):.9f}枚。",
        f"新候補最高の差は、再学習対照に対し{score(best)-score('control'):+.9f}枚、従来500に対し{score(best)-score('previous500'):+.9f}枚。",
        f"事前指定の主比較（履歴＋累積確率補助−対照）は{primary['mean_delta']:+.9f}枚。対局bootstrap参考95%区間は[{low:+.9f}, {high:+.9f}]で{primary_result}。",
        'この区間は1seedの学習結果に対する評価対局のばらつきを示す参考値で、学習乱数のばらつきは含まない。',
        f"分布NLLの最小は{LABELS[best_nll]}: {final['native_probability_metrics'][best_nll]['nll']:.9f}。一致枚数の順位と分けて評価する。",
        f"今回の最終100対局における一致枚数順位: {[LABELS[n] for n in ranking]}。",
        'この順位自体を見て方式を選ぶ場合は探索的選択になる。選ばれた方式の最終確認にはさらに別の未使用対局が必要。',
        '全体の一致枚数、分布NLL、2〜4枚の再現率は別の指標。3・4枚の予想件数を増やすだけで改善とは判定しない。',
        '全候補・負の結果・局面別指標・確率のクラス別成績・個票をcomparison.jsonとper_gameに保持する。']
    for k in [2,3,4]:
        c=next(v for v in final['allocation_metrics'][best]['all']['exact_count']['per_count'] if v['count']==k)
        lines.append(f"新候補最高の{k}枚完全一致: 予想{c['predicted']}件 / 正解{c['actual']}件 / precision {c['precision']:.9f} / recall {c['recall']:.9f}。")
    top=final['paired_comparisons']['control'][best]['all']
    interval=top['bonferroni7_bootstrap_reference_interval']
    lines.append(f"新候補最高の対照差に対する7候補Bonferroni参考区間: {interval}。")
    if interval[0]<=0<=interval[1]:
        lines.append('最高値の方式でも対照への上積みが明確とは判断できない。従来500との差には、同じ実験処理で対照を再学習した影響も含まれる。')
    nll_gain=final['native_probability_metrics']['history_tail']['nll']-final['native_probability_metrics']['control']['nll']
    lines.append(f"履歴＋累積確率補助のNLL差は対照比{nll_gain:+.9f}。分布の平均的な改善は、一致枚数の改善には直結しなかった。")
    rare=final['paired_comparisons']['control']['rare']['all']
    if rare['bonferroni7_bootstrap_reference_interval'][1]<0:
        lines.append(f"今回の希少事例重点学習は対照比{rare['mean_delta']:+.9f}枚で、参考区間も負の範囲。今回の置換割合・抽選方法では一致枚数が悪化した。")
    if all(next(v for v in final['allocation_metrics'][n]['all']['exact_count']['per_count'] if v['count']==k)['predicted']==0
           for n in list(CANDIDATES)+['ensemble'] for k in [3,4]):
        lines.append('新候補と対照では、配分結果の3枚・4枚予想は全て0件。0〜4枚の確率出力は保持しているが、今回の一致枚数最大化配分では3・4枚を選ぶ結果につながらなかった。')
    if (OUT/'completion.json').exists():
        done=json.loads((OUT/'completion.json').read_text())
        lines+=['', '容量整理',
            f"一時ファイル削除量: {done['logical_cache_files_removed_bytes']:,}bytes。WSL内で再利用可能になった量であり、Dの実空き増加量ではない。",
            f"Windows Dの実空き: {done['windows_d_free_bytes']:,}bytes。VHDXは非sparseのためtrimだけでは物理容量が戻っていない。オフライン縮小は実施していない。"]
    with (OUT/'comparison_report.txt').open('w',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n');f.flush();os.fsync(f.fileno())
    save(OUT/'evaluation_completed.json',dict(complete=True,final_games=100,development_games=100,
        exploratory_ranking=ranking,primary_delta=final['paired_comparisons']['control']['history_tail']['all']['mean_delta']))
    print('All candidates summarized',ranking,flush=True)

if __name__=='__main__':main()
