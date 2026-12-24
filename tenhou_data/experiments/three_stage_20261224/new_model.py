"""本研究モデル：ターン数に応じて3段階に変化する。±1・±2の河と捨て方＋序盤の字牌の捨て方。"""
import sys, os
from pathlib import Path
OUT = Path(__file__).resolve().parent; EXP = OUT.parent; sys.path.insert(0, str(OUT))
import base_network as N
from base_network import tf, np
from shared import SEEDS, sha, save_json, json, BASE, load
SPEC = (tf.TensorSpec([None, 410], tf.float32), tf.TensorSpec([None, 3, 34, 8], tf.uint8), tf.TensorSpec([None, 3, 3], tf.float32), tf.TensorSpec([None, 3, 7, 10], tf.float32))


def honor_features(x, extra, events):
    """[局面,相手3,字牌7,10]。各相手の最初の6打牌だけから作る公開情報。最後の列は段階の強さ。"""
    n = len(x); f = np.zeros((n, 3, 7, 10), np.float32); x = x.astype(np.float32)
    for o in range(3):
        hit = (events[:, :, 0] == o + 1) & (events[:, :, 1] == 3); order = np.cumsum(hit, 1); turn = order[:, -1]
        i, j = np.nonzero(hit & (order <= 6)); t = events[i, j, 2].astype(int) - 1; own = np.zeros((n, 34), np.float32); np.add.at(own, (i, t), 1)
        end = [s * 9 + k for s in range(3) for k in (0, 8)]; honor = own[:, 27:].sum(1); terminal = own[:, end].sum(1); mid = own.sum(1) - honor - terminal
        seat = (o + 1 - extra[:, 5].astype(int)) % 4; wind = extra[:, 4].astype(int)
        f[:, o, :, 0] = (honor[:, None] - own[:, 27:]) / 6; f[:, o, :, 1] = own[:, 27:] / 2      # ほかの字牌／その字牌
        f[:, o, :, 2] = terminal[:, None] / 6; f[:, o, :, 3] = mid[:, None] / 6; f[:, o, :, 4] = np.minimum(turn, 6)[:, None] / 6
        f[:, o, 4:, 5] = 1; f[np.arange(n), o, seat, 6] = 1; f[np.arange(n), o, wind, 7] = 1        # 三元牌・自風・場風
        f[:, o, :, 8] = x[:, 355 + 27:355 + 34] / 4
        riichi = x[:, 139 + 71 * o + 69] > 0; meld = x[:, 139 + 71 * o + 68]
        # 6打牌まで1、13打牌で0.3までなめらかに下げる。リーチ・2鳴きで0.3、1鳴きで0.65以下。
        w = 1 - .7 * np.clip((turn - 6) / 7, 0, 1); w = np.where(riichi | (meld >= 2), .3, np.where(meld == 1, np.minimum(w, .65), w)); f[:, o, :, 9] = w[:, None]
    return f


def make(seed):
    base = N.make('phase', seed); D = tf.keras.layers.Dense
    class New(tf.keras.Model):
        def __init__(self):
            super().__init__(name='three_stage'); self.base = base; self.early_hidden = D(16, activation='gelu', use_bias=False); self.early_out = D(5, use_bias=False, kernel_initializer='zeros')
        def call(self, inputs, training=False):
            g, timing, state, honor = inputs; lp = self.base((g, timing, state), training=training)          # ±1・±2の部分
            add = honor[..., 9:] * self.early_out(self.early_hidden(honor[..., :9])); add = tf.concat([tf.zeros([tf.shape(g)[0], 3, 27, 5]), add], 2)
            return tf.nn.log_softmax(lp + add, -1)                                                        # 起こりえない枚数は-1e9のまま
    return New()


def data(role):
    a = dict(load(role)); a['honor'] = honor_features(np.asarray(a['x']), np.asarray(a['extra']), np.load(OUT / 'cache' / role / 'events.npy', mmap_mode='r')); return a


def pack(a, ix): return a['g'][ix], np.asarray(a['timing'][ix]), np.asarray(a['state'][ix]), a['honor'][ix]
