"""本研究モデルの手出し・ツモ切り「なし」。区別だけを消し、時期・枚数・学習条件は「あり」と同じ。"""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'three_stage_20261224'))
from train_new import *
def nocut(t): t = np.asarray(t); r = np.zeros_like(t); r[..., 0::2] = t[..., 0::2] + t[..., 1::2]; return r      # 手出し＋ツモ切りの合計だけを渡す
if __name__ == '__main__':
    a, v = data('train'), data('development'); full = np.asarray(v['timing'])
    for d in (a, v): d['timing'] = nocut(d['timing'])
    swap = full.copy(); swap[..., 0::2], swap[..., 1::2] = full[..., 1::2], full[..., 0::2]
    assert np.array_equal(nocut(swap), v['timing']) and np.array_equal(v['timing'].sum((-1)), full.sum(-1)) and not np.array_equal(full, v['timing'])
    print('手出しとツモ切りを入れ替えても入力は同じ＝区別は残っていない')
    for s in SEEDS:
        out = HERE / f'models/{s}'; out.mkdir(parents=True, exist_ok=True)
        if (out / 'complete.json').exists(): continue
        b, h, sec, n = fit(s, out, a, v); save_json(out / 'complete.json', dict(best_epoch=b[1], development=b[0], seconds=sec, parameters=n, weights_sha256=sha(out / 'best.weights.h5'), history=h))
        o = json.load(open(OUT / f'models/{s}/complete.json')); assert o['parameters'] == n; print(s, 'なし', round(b[0], 5), f'{b[1]}周目', 'あり', round(o['development'], 5), f"{o['best_epoch']}周目", '学習した周', len(h), round(sec), '秒', flush=True)
