"""Serial timings on shared outcome-blind positions; no labels enter inference."""
from pathlib import Path
import hashlib
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT, SEED, read, save, sha, fsync, require_baseline
from evaluate import MODELS, load_model, public_forward, generator, score_sets, temperature, sigmoid, logit, model_fingerprint
from pifw_overlap_allocation import allocate_max_expected_overlap
import numpy as np


def inputs(game, role, position):
    with np.load(OUT/'data'/role/(game['game_id']+'.npz')) as public:
        x = public['x'][position:position+1].astype(np.float32)
        extra = public['extra'][position:position+1]
        events = public['events'][position:position+1]
        state_index = int(public['state_index'][position])
    record = read(OUT/'data'/role/(game['game_id']+'.json'))['records'][position]
    seed = int.from_bytes(hashlib.sha256(f'{SEED}:{game["game_id"]}:{state_index}'.encode()).digest()[:4], 'big') % (2**31-1)
    return x, extra, events, record['request'], frozenset(record['candidates']), seed


def measure(name):
    assert read(OUT/'pipeline_status.json')['status'] == 'complete'
    require_baseline()
    model = load_model(name)
    cal = read(OUT/'probability_calibration.json')[name]
    policy = read(OUT/'model_selection.json')['warning_policies'][name]
    threshold = (policy['selected'] or policy['diagnostic_fallback'] or {'threshold': 1.})['threshold']
    def infer(public):
        x, extra, events, request, candidates, seed = public
        start = time.perf_counter()
        result = public_forward(model, name, x, extra, events)
        p = temperature(result['p'], cal['count_temperature'])
        allocate_max_expected_overlap(p[0], x[0, -35:-1].astype(int), extra[0, :3].astype(int))
        if name in ('current', 'history_joint'):
            hands = generator(model, name, x[0], extra[0], events[0], result['p'][0], seed)
            risk = score_sets(hands, request, candidates)['union']
        else:
            risk = result['union'][0]
        risk = sigmoid(cal['union_platt'][0]*logit(risk)+cal['union_platt'][1])
        all_safe = np.all((extra[0, 20:122]+extra[0, 122:224]).reshape(3,34)>0, axis=0)
        risk[all_safe] = 0
        np.asarray([risk[t-1] >= threshold for t in candidates])
        return time.perf_counter()-start
    warm_game = read(OUT/'data/calibration/complete.json')['games'][0]
    infer(inputs(warm_game, 'calibration', 0))
    games = read(OUT/'data/final/complete.json')['games']
    elapsed, chosen = [], []
    for i, game in enumerate(games):
        position = int.from_bytes(hashlib.sha256(f'{SEED}:timing:{game["game_id"]}'.encode()).digest()[:8], 'big') % game['positions']
        elapsed.append(infer(inputs(game, 'final', position)))
        chosen.append([game['game_id'], position])
        if (i+1)%100 == 0: print('timing', name, i+1, '/', len(games), flush=True)
    elapsed = np.asarray(elapsed)
    weights = np.random.default_rng(SEED+390).multinomial(len(games), [1/len(games)]*len(games), size=20000).astype(float)
    summary = dict(model=name, model_fingerprint=model_fingerprint(name), protocol_sha256=sha(OUT/'protocol.json'),
        games=len(games), positions=chosen, seconds=elapsed.tolist(), mean_seconds=float(elapsed.mean()),
        mean_ci95=np.percentile(weights@elapsed/len(games), [2.5,97.5]).tolist(),
        median_seconds=float(np.median(elapsed)), p95_seconds=float(np.percentile(elapsed,95)))
    save(OUT/'timing'/f'{name}.json', summary)


def all_models():
    for name in MODELS:
        subprocess.run([sys.executable, '-B', str(OUT/'bounded.py'), 'checks/timing_check.py', name], check=True)
    result = {name: read(OUT/'timing'/f'{name}.json') for name in MODELS}
    assert all(r['positions'] == result['current']['positions'] for r in result.values())
    save(OUT/'timing_summary.json', dict(complete=True, models=result,
        method='serial; same one outcome-blind position per final game; 20000 game bootstrap; excludes loading, warmup, GUI transport and optional 4096-proposal diagnostics; includes allocation, calibrated ron score and 128 hypotheses when required'))
    lines = ['同じ300局面での計算時間実測', '',
        '学習と最終評価の全処理が終わった後、各モデルを順番に実行。TensorFlow CPU、intra4/inter2。',
        '1対局から1局面を対局IDと固定seedで選び、全モデルで同じ300局面を使用。正解ラベルは読まない。',
        'モデル推論・共通の手牌配分・合法ロン確率の補正・閾値比較を含む。',
        '現行モデルと補助学習なし履歴モデルは128組の仮手牌の生成・ロン判定も含む。他は直接の合法ロン出力を使用。',
        'モデル読込・初回ウォームアップ・GUI通信・任意の最大4096提案の構造診断を除く。',
        '比較結果.txtの処理時間は各対局の代表単件推論時間を使った近似値。本表は共通局面の処理を個別に計測し、手牌配分も含めた補足実測。',
        '平均の95%区間は対局単位20,000回ブートストラップ。実機の負荷による変動を含む。', '',
        'モデル | 平均ms [95%区間] | 中央値ms | 95パーセンタイルms']
    for name, r in result.items():
        lines.append(f"{name} | {r['mean_seconds']*1000:.3f} [{r['mean_ci95'][0]*1000:.3f}, {r['mean_ci95'][1]*1000:.3f}] | {r['median_seconds']*1000:.3f} | {r['p95_seconds']*1000:.3f}")
    target = OUT/'計算時間実測.txt'
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8'); fsync(target)
    require_baseline()
    print('Serial timing complete', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'all': all_models()
    else:
        assert sys.argv[1] in MODELS
        measure(sys.argv[1])
