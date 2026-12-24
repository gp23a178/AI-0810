"""固定済みモデルの、手牌状態と危険牌の予測（最終評価）。"""
from core import *
import state, danger
for s in SEEDS:
    for v in PROTOCOL['state']['variants']: write(HERE / f'scores/state_{v}_{s}.npy', state.apply(v, s, 'final'))
    for v in ('research', 'nocut'): state.tenpai(v, s, 'final')
    for v in PROTOCOL['danger']['variants']:
        D = danger.Data('final', v, s); m = danger.network(v, len(danger.NAMES) + len(danger.NEW), s); m.load_weights(HERE / f'models/danger_{v}_{s}/best.weights.h5'); write(HERE / f'scores/danger_{v}_{s}.npy', danger.predict(m, D))
    print('予測終了', s, flush=True)
