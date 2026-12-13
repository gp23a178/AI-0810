"""Read-only artifact audit and public-riichi sampling diagnostics."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, SEED, read, save, sha, code_hashes, require_baseline, fsync
from evaluate import MODELS, model_fingerprint
import numpy as np


def main():
    require_baseline()
    completion = read(OUT/'completion.json')
    assert completion['complete']
    assert completion['report_sha256'] == sha(OUT/'比較結果.txt')
    assert completion['summary_sha256'] == sha(OUT/'final_summary.json')
    protocol = read(OUT/'protocol.json')
    assert protocol['sources'] == code_hashes()
    assert protocol['datasets_sha256'] == sha(OUT/'datasets.json')
    selection = read(OUT/'model_selection.json')
    assert selection['calibration'] == sha(OUT/'probability_calibration.json')
    assert selection['weights'] == {m: model_fingerprint(m) for m in MODELS}
    data_files = prediction_files = 0
    for role in ('train', 'development', 'calibration', 'threshold', 'final'):
        marker = read(OUT/'data'/role/'complete.json')
        assert marker['label_version'] == 4
        for game in marker['games']:
            assert sha(OUT/'data'/role/(game['game_id']+'.npz')) == game['npz_sha256']
            data_files += 1
        if role not in ('calibration', 'threshold', 'final'):
            continue
        for model in MODELS:
            directory = OUT/'predictions'/role/model
            assert read(directory/'complete.json')['games'] == len(marker['games'])
            for game in marker['games']:
                path = directory/(game['game_id']+'.npz')
                meta = read(path.with_suffix('.json'))
                assert meta['sha256'] == sha(path)
                assert meta['fingerprint'] == dict(model=model_fingerprint(model),
                    data=game['npz_sha256'], protocol=sha(OUT/'protocol.json'))
                with np.load(path) as predicted, np.load(OUT/'data'/role/path.name) as public:
                    p = predicted['p']
                    assert p.shape == (game['positions'], 3, 34, 5)
                    assert np.isfinite(p).all() and np.all(p >= 0) and np.all(p <= 1+1e-6)
                    assert np.allclose(p.sum(-1), 1, atol=2e-5)
                    for key in ('ron', 'union', 'conditional_union'):
                        a = predicted[key]
                        assert np.isfinite(a).all() and np.all(a >= -1e-6) and np.all(a <= 1+1e-6)
                    chosen = predicted['sampled'].astype(bool)
                    points = predicted['generated_point'][chosen]
                    assert np.array_equal(points.sum(-1), public['extra'][chosen, :3])
                    assert np.all(points.sum(1) <= public['x'][chosen, -35:-1])
                    assert np.all(predicted['proposals'][chosen] >= 128)
                    assert np.all(predicted['proposals'][chosen] <= 4096)
                    assert np.all(predicted['accepted'][chosen] <= 128)
                prediction_files += 1
            print('audited', role, model, flush=True)
    assert not list(OUT.rglob('*.partial.*'))
    assert not list(OUT.rglob('failures.json'))
    games = read(OUT/'data/final/complete.json')['games']
    first_final = min((OUT/'data/final'/(g['game_id']+'.npz')).stat().st_mtime_ns for g in games)
    assert first_final >= (OUT/'model_selection.json').stat().st_mtime_ns
    weights = np.random.default_rng(SEED+390).multinomial(len(games), [1/len(games)]*len(games), size=20000).astype(float)
    def metric(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        den = weights@b
        values = np.divide(weights@a, den, out=np.full(len(den), np.nan), where=den>0)
        values = values[np.isfinite(values)]
        return dict(numerator=int(a.sum()), denominator=int(b.sum()), value=float(a.sum()/b.sum()) if b.sum() else None,
                    ci95=np.percentile(values, [2.5, 97.5]).tolist() if len(values) else None)
    diagnostics = {}
    for model in MODELS:
        by_group = {key: [] for key in ('any_riichi', 'one_riichi', 'multiple_riichi', 'no_riichi')}
        for game in games:
            path = OUT/'predictions/final'/model/(game['game_id']+'.npz')
            records = read(OUT/'data/final'/(game['game_id']+'.json'))['records']
            riichi = np.array([sum(bool(r['request']['observation']['riichi'][(r['request']['observation']['observer']+j)%4])
                                  for j in (1,2,3)) for r in records])
            with np.load(path) as p:
                chosen = p['sampled'].astype(bool)
                for key, mask in dict(any_riichi=riichi>0, one_riichi=riichi==1,
                                      multiple_riichi=riichi>=2, no_riichi=riichi==0).items():
                    use = chosen & mask
                    by_group[key].append([int((p['accepted'][use]>=128).sum()), int(use.sum())])
        diagnostics[model] = {}
        for key, values in by_group.items():
            a = np.array(values)
            result = metric(a[:,0], a[:,1])
            used = a[:,1] > 0
            n = int(used.sum())
            successes = int(((a[:,0] == a[:,1]) & used).sum())
            if not n:
                interval = None
            elif successes == 0:
                interval = [0., 1-.025**(1/n)]
            elif successes == n:
                interval = [.025**(1/n), 1.]
            else:
                z = 1.959963984540054; p = successes/n; den = 1+z*z/n
                center = (p+z*z/(2*n))/den
                half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
                interval = [center-half, center+half]
            result['game_all_success'] = dict(successes=successes, games=n, ci95=interval,
                estimand='all selected positions in a game satisfy sampling support',
                method='exact binomial for all/zero successes; Wilson otherwise')
            diagnostics[model][key] = result
    result = dict(complete=True, data_files=data_files, prediction_files=prediction_files,
        protocol_sha256=sha(OUT/'protocol.json'), report_sha256=sha(OUT/'比較結果.txt'),
        final_created_after_selection=True, production_unchanged=True, sources_unchanged=True,
        distributions_finite_and_normalized=True, generated_points_physically_valid=True,
        no_partial_files=True, riichi_sample_support=diagnostics)
    save(OUT/'artifact_integrity.json', result)
    lines = ['保存ファイルと立直局面の補足検証', '',
        f'圧縮教師データ{data_files}件、予測ファイル{prediction_files}件のハッシュと完了状態を確認。',
        '予測確率の有限性・正規化、生成手牌の枚数と公開残枚数の制約を確認。',
        '現行モデル・凍結済み研究ソース・対局分割の変更なし。未完了のpartialファイル・失敗マーカーなし。',
        '最終データの作成時刻は、重み・補正・閾値を固定した時刻以降。', '',
        '主報告の「128有効組確保率」は非立直局面も含む全対象局面での割合。',
        '以下は同じ各対局8局面までの標本を、公開されている立直者数で区分したもの。',
        '4096提案までに、立直者全員がテンパイとなる手牌を128組確保できたかを評価。',
        '分子/分母は成功局面数/対象局面数。95%区間は対局単位20,000回ブートストラップ。',
        '非立直局面はテンパイ条件がないため、立直局面と区別して読む。',
        '局面単位ブートストラップの0%・100%区間は退化し得る。将来の失敗率0を保証しない。',
        '併記する対局単位全件成功率は、対象局面があった対局のうち、その全局面で128組を確保できた対局の割合。',
        'この追加指標は局面単位の成功率とは異なる。全件成功・全件失敗では正確二項95%区間を使用する（他はWilson）。']
    for model, groups in diagnostics.items():
        for group, m in groups.items():
            lines.append(f"{model} {group}: {m['numerator']}/{m['denominator']}、割合={m['value']}、95%区間={m['ci95']}")
            b = m['game_all_success']
            lines.append(f"  対局単位全件成功: {b['successes']}/{b['games']}、95%区間={b['ci95']}")
    target = OUT/'補足検証.txt'
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8'); fsync(target)
    print('Artifact audit complete', data_files, prediction_files, flush=True)


if __name__ == '__main__':
    main()
