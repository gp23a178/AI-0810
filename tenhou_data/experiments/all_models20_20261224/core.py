"""2026-12-24 全モデル比較の共通処理。過去の実験フォルダは読むだけ。"""
import os, sys, json, hashlib
from pathlib import Path
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1'); os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2'); os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
import numpy as np
HERE = Path(__file__).resolve().parent; EXP = HERE.parent; ROOT = EXP.parents[1]
PHASE = EXP / 'three_stage_20261224'; BASE = EXP / 'plain_river1000_20261222'; RON = EXP / 'ron_direct4000_20261223'
SEEDS = (2026121301, 2026121302, 2026121303); EPOCHS = 20
PROTOCOL = dict(
    date='2026-12-24', epochs=EPOCHS, seeds=SEEDS, order='1本ずつ順番に学習。最良の周は調整用の対局の損失で選ぶ',
    hand=dict(train='1000対局（前回と同じ）', development='200対局（前回と同じ）', schedule='前回と同じ120周用の学習率のまま20周で止める',
        variants=dict(standard='標準', old='旧（周辺牌の枚数）', research='本研究（周辺牌の捨て方＋局面の強さ）', nocut='本研究（手出し・ツモ切りなし）'),
        primary='平均一致枚数', contrasts=[['old', 'standard'], ['research', 'old'], ['research', 'standard'], ['research', 'nocut']]),
    state=dict(train='4000対局', development='400対局', target='リーチしていない相手のシャンテン数（0/1/2/3以上）',
        variants=dict(standard='標準', research='本研究', score='本研究＋点数差・一発・ダブルリーチ', nocut='本研究（手出し・ツモ切りなし）'),
        primary='対数損失（小さいほど良い）', contrasts=[['research', 'standard'], ['score', 'research'], ['research', 'nocut']]),
    danger=dict(train='4000対局', development='400対局', target='相手3人の誰かが合法的にロンできる牌',
        variants=dict(standard='標準', oldhand='旧モデルの手牌予測を使う版', research='本研究', score='本研究＋点数差・一発・ダブルリーチ', nocut='本研究（手出し・ツモ切りなし）'),
        primary='AP（大きいほど良い）', contrasts=[['research', 'standard'], ['research', 'oldhand'], ['score', 'research'], ['research', 'nocut']],
        tenpai='テンパイ確率は、学習局面を含まない半分ずつの手牌状態モデルで計算。oldhandとscoreも本研究と同じ確率を使う'),
    adoption='点数差などは、調整用の対局で3回とも良くなった場合だけ入れる（手牌状態=対数損失、危険牌=AP）',
    final='どの学習・調整にも使っていない400対局。全モデルの固定後に正解を作る。対局単位の再抽出2000回、モデルの種類ごとに比較数で調整した同時95%区間')


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p, v):
    t = Path(str(p) + '.tmp')
    with t.open('w') as f: json.dump(v, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)
def write(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = Path(str(p) + '.tmp')
    with t.open('wb') as f: np.save(f, v); f.flush(); os.fsync(f.fileno())
    os.replace(t, p)
sys.path.insert(0, str(PHASE)); from shared import features as timing_features; sys.path.pop(0)


def nocut(t):
    """手出しとツモ切りを合算し、区別を消す（形は同じ）。"""
    r = np.zeros_like(t); r[..., 0::2] = t[..., 0::2] + t[..., 1::2]; return r


MIDDLE = np.zeros((3, 34), np.float32); MIDDLE[0, 27:] = 1
for _t in range(27): MIDDLE[1 if _t % 9 in (0, 8) else 2, _t] = 1


def state_features(x, extra, events, timing):
    """相手ごとの公開情報。戻り値: 標準[n,3,k]、手出し関係の列番号、点数など[n,3,5]"""
    n = len(x); ev = events; parts, cut_cols, width = [], [], 0
    def add(v, cut=False):
        nonlocal width
        v = np.asarray(v, np.float32); parts.append(v)
        if cut: cut_cols.extend(range(width, width + v.shape[-1]))
        width += v.shape[-1]
    status = np.stack([x[:, s + 68:s + 70] for s in (139, 210, 281)], 1).astype(np.float32)
    meld = np.stack([x[:, s + 34:s + 68] for s in (139, 210, 281)], 1).astype(np.float32)
    add(status); add(meld)
    add(np.repeat(extra[:, None, 3:4] / 70, 3, 1))
    periods = (timing[..., 0::2] + timing[..., 1::2]).astype(np.float32)          # [n,3,34,4]
    add(np.einsum('nokp,ck->nocp', periods, MIDDLE).reshape(n, 3, 12))
    cut = np.zeros((n, 3, 7), np.float32); turn = np.zeros((n, 3, 1), np.float32); others = np.zeros((n, 3, 1), np.float32)
    declared = (ev[:, :, 1] == 10)
    for o in range(3):
        d = (ev[:, :, 0] == o + 1) & (ev[:, :, 1] == 3); order = np.cumsum(d, 1); last = order[:, -1:]
        hand = d & ((ev[:, :, 3] & 1) == 0); after = d & (np.cumsum(declared & (ev[:, :, 0] != o + 1), 1) > 0)
        turn[:, o, 0] = last[:, 0]; others[:, o, 0] = after.sum(1)
        cut[:, o, 0] = hand.sum(1); cut[:, o, 1] = hand.sum(1) / np.maximum(last[:, 0], 1)
        for k in range(3): cut[:, o, 2 + k] = (hand & (order == last - k)).any(1)
        cut[:, o, 5] = (hand & after).sum(1); cut[:, o, 6] = (hand & after).sum(1) / np.maximum(after.sum(1), 1)
    add(turn); add(others); add(cut, True)
    add(np.repeat(x[:, None, 34:68], 3, 1))
    add(np.repeat(np.eye(4, dtype=np.float32)[extra[:, 4].astype(int) % 4][:, None], 3, 1))
    seat = (np.arange(1, 4)[None] - extra[:, 5].astype(int)[:, None]) % 4; add(np.eye(4, dtype=np.float32)[seat])
    riichi = np.concatenate([x[:, None, 68 + 69].astype(np.float32), status[:, :, 1]], 1); add(np.stack([riichi.sum(1) - riichi[:, o + 1] for o in range(3)], 1)[..., None])
    s = extra[:, 8:12].astype(np.float32); rows = []
    for o in range(1, 4):
        rest = np.delete(s, o, 1)
        rows.append(np.stack([s[:, o] - s[:, 0], s[:, o] - rest.max(1), s[:, o] - rest.min(1), extra[:, 12 + o], extra[:, 16 + o]], 1))
    return np.concatenate(parts, -1), cut_cols, np.stack(rows, 1).astype(np.float32)
