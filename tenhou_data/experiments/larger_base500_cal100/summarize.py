"""Aggregate all paired results; preserve improvements and regressions equally."""
import importlib.util,json,os
from pathlib import Path
import numpy as np
from prepare import ROOT,OUT,OLD,NAME,REFERENCE,atomic_json,model_hashes
spec=importlib.util.spec_from_file_location('archive_summary',ROOT/'tenhou_data/experiments/archive_holdout_100/summarize.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
LABELS=dict(mse39='現行39対局MSE',mse200='200対局MSE',context200='従来最良・基本200＋条件付き補正100',
    raw500='基本500・補正なし',context500='新・基本500＋条件付き補正100')

def summarize(role):
    directory=OUT/role;config=json.loads((directory/'evaluation_config.json').read_text())
    records=[json.loads(p.read_text()) for p in sorted((directory/'per_game').glob('*.json'))]
    assert len(records)==len({r['game_id'] for r in records})==100
    assert all(r['config_hash']==config['hash'] and len(r['evaluation_case_indices'])==len(set(r['evaluation_case_indices']))==128 for r in records)
    selection=json.loads((OUT/'selection.json').read_text()) if role=='final' else json.loads((OLD/'selection.json').read_text())
    assert {r['game_id'] for r in records}=={g['game_id'] for g in selection['final_test_games']}
    allocation=helper.sum_stats([r['allocated'] for r in records]);point=helper.sum_stats([r['point'] for r in records]);native=helper.sum_stats([r['native'] for r in records])
    for n,groups in allocation.items():
        assert groups['all']['targets']==38400 and np.asarray(groups['all']['matrix']).sum()==1305600
        for split in [('river_0_5','river_6_11','river_12_plus'),('closed','open'),('riichi','not_riichi')]:
            np.testing.assert_array_equal(sum(groups[g]['matrix'] for g in split),groups['all']['matrix'])
    positions=sum(r['positions'] for r in records)
    for n,s in native.items():assert s['n']==positions*12*34 and np.asarray(s['matrix']).sum()==s['n']
    rng=np.random.default_rng(42);sample=rng.integers(0,100,(20000,100));comparisons={}
    source={g['game_id']:g['source_player'] for g in selection['final_test_games']}
    sources=sorted(set(source.values()));source_indices=np.array([sources.index(source[r['game_id']]) for r in records])
    cluster_sample=rng.integers(0,len(sources),(20000,len(sources)))
    for baseline in ['context200','mse200','mse39','raw500']:
        comparisons[baseline]={}
        for group in allocation['context500']:
            num=np.array([r['allocated']['context500'][group]['matched']-r['allocated'][baseline][group]['matched'] for r in records])
            den=np.array([r['allocated']['context500'][group]['targets'] for r in records])
            d=den[sample].sum(1);valid=d>0;delta=num[den>0]/den[den>0]
            stats=dict(mean_delta=float(num.sum()/max(1,den.sum())),game_bootstrap_95pct=np.quantile(num[sample].sum(1)[valid]/d[valid],[.025,.975]),
                games_improved=int((delta>0).sum()),games_tied=int((delta==0).sum()),games_worse=int((delta<0).sum()))
            if group=='all':
                ns=np.bincount(source_indices,weights=num);ds=np.bincount(source_indices,weights=den)
                stats['source_player_cluster_bootstrap_95pct']=np.quantile(ns[cluster_sample].sum(1)/ds[cluster_sample].sum(1),[.025,.975])
            comparisons[baseline][group]=stats
    result=helper.plain(dict(role=role,games=100,positions=positions,allocation_cases=12800,
        allocation_metrics={n:{g:helper.alloc_summary(s) for g,s in groups.items()} for n,groups in allocation.items()},
        point_metrics={n:{g:helper.point_summary(s) for g,s in groups.items()} for n,groups in point.items()},
        native_probability_metrics={n:helper.native_summary(s) for n,s in native.items()},paired_new_minus_baseline=comparisons,
        model_hashes=config['model_hashes'],labels=LABELS))
    atomic_json(directory/'comparison.json',result);return result

def main():
    selected=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selected['frozen_reference_hashes']
    final,dev=summarize('final'),summarize('development')
    lines=['独立対局増加・基本500＋局面条件付き補正100の比較（2026-12-06）','',
        '新モデル: '+NAME,'比較対象: '+REFERENCE,'',
        '変更: 基本NNの学習を200から500対局へ拡張。元200を全件保持し、新しい300対局を追加した。',
        '前回と同じ独立100対局で、196パラメータの局面条件付き全5クラス補正を学習。0〜4枚分布と一致枚数最大化配分を維持。',
        '基本NNは390特徴量・64/32・ReLU・Dropout0.15・L2=0.001・Adam0.001・batch128・12epoch・seed42。',
        '補正も従来と同じ12epoch・Adam0.001・batch128・L2=0.00001・seed42。打牌順序・手出し区別は今回追加していない。',
        '基本500と補正100の合計600対局。基本NNの正規化は基本500の学習データだけから計算した。',
        '新規最終100対局は過去使用済み対局・基本500・補正100から分離し、学習前に固定した。',
        '学習量増加に伴い更新回数も増える。正規化統計も変化するため、多様性だけの効果を単独で測定する実験ではない。',
        'ディスク節約のため配列の物理的な二重シャッフル保存を避け、同じ観測ケースの順列を読み出し時に適用。補正は固定確率だけを保存し信号は再計算。',
        'steps_per_execution=32は実行をまとめる設定であり、batch128の勾配更新を32回ごとに1回へ変更する設定ではない。',
        'GPUは使用せずTensorFlow/KerasのCPU環境で学習。既存モデル・GUI/engine・既定モデルは変更していない。','']
    for result,title in [(final,'新しい未使用100対局・最終確認'),(dev,'前回最終100対局・今回から開発用比較')]:
        lines+=[title,f"全{result['positions']:,}局面。配分は同じ128観測/対局、計12800観測。表示閾値0.35、保有判定0.5。",
            '方式 / 平均一致枚数 / 表示的中率 / 平均表示枚数 / MAE / MSE / 保有F1']
        for n,label in LABELS.items():
            a=result['allocation_metrics'][n]['all'];p=result['point_metrics'][n]['all']
            lines.append(f"{label} / {a['mean_matched']:.9f} / {a['display_precision']:.9f} / {a['display_mean_tiles']:.6f} / {p['mae']:.9f} / {p['mse']:.9f} / {p['presence_f1']:.9f}")
        for n in ['context200','mse200','mse39']:
            c=result['paired_new_minus_baseline'][n]['all']
            lines.append(f"新−{LABELS[n]}: {c['mean_delta']:+.9f}枚、対局bootstrap参考95%区間{c['game_bootstrap_95pct']}、改善/同点/悪化 {c['games_improved']}/{c['games_tied']}/{c['games_worse']}。対象者cluster参考区間{c['source_player_cluster_bootstrap_95pct']}")
        lines+=['確率分布NLL / Brier（小さいほど良い）']
        for n in ['context200','raw500','context500']:
            p=result['native_probability_metrics'][n];lines.append(f"{LABELS[n]} / {p['nll']:.9f} / {p['brier']:.9f}")
        lines+=['局面別平均一致枚数: 群 / 従来200＋補正100 / 新500＋補正100']
        for group in result['allocation_metrics']['context500']:
            lines.append(f"{group} / {result['allocation_metrics']['context200'][group]['mean_matched']:.9f} / {result['allocation_metrics']['context500'][group]['mean_matched']:.9f}")
        lines+=['枚数別の配分成績: モデル / 枚数 / 正解数 / 予想数 / 完全一致数 / precision / recall']
        for n in ['context200','context500']:
            for c in result['allocation_metrics'][n]['all']['exact_count']['per_count']:
                lines.append(f"{LABELS[n]} / {c['count']} / {c['actual']} / {c['predicted']} / {c['correct']} / {c['precision']:.9f} / {c['recall']:.9f}")
        lines+=['']
    delta=final['paired_new_minus_baseline']['context200']['all']['mean_delta']
    before=final['allocation_metrics']['context200']['all'];after=final['allocation_metrics']['context500']['all']
    lines+=['結果の解釈',f'主比較の平均一致枚数差: {delta:+.9f}枚。改善・悪化はこの値と区間、局面別・枚数別成績を合わせて判断する。',
        f"全体の一致枚数は小幅改善。2枚の完全一致再現率は{before['exact_count']['per_count'][2]['recall']*100:.4f}%から{after['exact_count']['per_count'][2]['recall']*100:.4f}%へ低下。新モデルの3枚予想{after['exact_count']['per_count'][3]['predicted']}件・4枚予想{after['exact_count']['per_count'][4]['predicted']}件。複数枚を見抜く課題は残る。",
        f"保有F1も{final['point_metrics']['context200']['all']['presence_f1']:.9f}から{final['point_metrics']['context500']['all']['presence_f1']:.9f}へわずかに低下。全指標での改善ではない。",
        '最終100対局も同じアーカイブ対象者を含み、未知選手への汎化を測定してはいない。bootstrap区間は相関の残る参考値。',
        '学習はseed42の1回。bootstrap区間には初期値や学習乱数を変えたときのばらつきは含まれない。',
        '0〜4枚の確率を出せることと、3・4枚を十分正しく選べることは区別する。',
        'この結果を見て方式を変える際は、新規最終100対局も以後は開発用に扱い、別の最終評価を確保する。',
        '根拠となる設定・個票はselection.json、各チェックポイント、final/per_game、development/per_gameに保持する。',
        '保存前検証のTensor/NumPy混在エラーは、12epoch終了済みチェックポイントから入力型だけを修正して復旧した。追加の学習更新は行っていない。export_recovery.jsonと学習・復旧ソースのSHA256を保持する。',
        '元200由来のデータ選択メタデータを新しい追加300対局の条件へ訂正した。重みは不変。metadata_repair.jsonに記録。']
    cleanup=OUT/'array_cleanup.json'
    if cleanup.exists() and json.loads(cleanup.read_text())['complete']:
        lines.append('容量整理: 検証後に再生成用arrays/のみ削除済み。モデル・元牌譜・CSV・チェックポイント・正式評価数値は保持。削除前の配列SHA256と設定はarray_cleanup.jsonに保存。')
    p=OUT/'comparison_report.txt'
    with p.open('w',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n');f.flush();os.fsync(f.fileno())
    fd=os.open(OUT,os.O_RDONLY);os.fsync(fd);os.close(fd)
    atomic_json(OUT/'evaluation_completed.json',dict(final_games=100,development_games=100,new_minus_previous=delta))
    print('Comparison completed; new minus previous:',delta,flush=True)

if __name__=='__main__':main()
