"""手牌予測3モデル（標準・河考慮・本研究）の共通処理。"""
import sys, json, hashlib, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'plain_river1000_20261222'
PREV = HERE.parent / 'riichi_anchor1000_20261221'
RON = HERE.parent / 'ron_direct4000_20261223'
SEEDS = (2026121301, 2026121302, 2026121303)
NAMES = {'plain': '標準モデル', 'river': '河考慮モデル', 'new': '本研究モデル'}
KEYS = ('x', 'extra', 'events', 'y')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(p, v):
    t = Path(str(p) + '.tmp')
    with t.open('w', encoding='utf-8') as f:
        json.dump(v, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)


def features(x, events):
    """相手ごとに、捨てた牌を時期4区分×手出し/ツモ切りで数える。公開情報だけを使う。
    timing: [局面,相手3,牌34,8]  state: [局面,相手3,(進行度,リーチ,鳴き)]"""
    n = len(x); timing = np.zeros((n, 3, 34, 8), np.uint8); state = np.zeros((n, 3, 3), np.float32)
    for o in range(3):
        hit = (events[:, :, 0] == o + 1) & (events[:, :, 1] == 3)
        order = np.cumsum(hit, 1)
        i, j = np.nonzero(hit)
        period = np.minimum((order[i, j] - 1) // 4, 3)          # 1-4 / 5-8 / 9-12 / 13打牌目以降
        np.add.at(timing, (i, o, events[i, j, 2].astype(int) - 1, period * 2 + (events[i, j, 3] & 1)), 1)
        riichi = (x[:, 139 + 71 * o + 69] > 0).astype(np.float32); meld = x[:, 139 + 71 * o + 68].astype(np.float32)
        # 5打牌目から上がり始め12打牌目で1。リーチまたは2回鳴いたら1、1回鳴いたら0.5以上。
        progress = np.maximum.reduce([np.clip((order[:, -1] - 4) / 8, 0, 1), riichi, np.minimum(meld / 2, 1)])
        state[:, o] = np.stack([progress, riichi, np.minimum(meld, 4) / 4], 1)
    return timing, state


def load(role):
    d = HERE / 'cache' / role
    a = {k: np.load(d / f'{k}.npy', mmap_mode='r') for k in ('x', 'extra', 'y', 'game', 'timing', 'state')}
    a['g'] = np.concatenate([a['x'].astype(np.float32), a['extra'][:, :20]], 1)
    return a
