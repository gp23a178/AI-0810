"""Public features per (decision, opponent, tile kind). No private field is read here."""
import os, sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1'); os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
from prepare import OUT, ROOT, read, save

KIND = np.arange(34)
OFFSETS = (-3, -2, -1, 0, 1, 2, 3)
NEAR = KIND[:, None] + np.array(OFFSETS)
VALID = ((KIND[:, None] < 27) & (NEAR >= 0) & (NEAR < 27) & (NEAR // 9 == KIND[:, None] // 9)) | (np.array(OFFSETS) == 0)
NEAR = np.where(VALID, NEAR, 0)


def around(v):
    """[..., 34] -> [..., 34, 7]: same-suit neighbours, zero across suit borders."""
    return v[..., NEAR] * VALID


class Rows:
    """Bounded row access to an .npy file: explicit reads, page cache released as we go."""

    def __init__(self, path):
        a = np.load(path, mmap_mode='r'); self.shape, self.dtype, self.offset = a.shape, a.dtype, a.offset
        del a
        self.row = int(np.prod(self.shape[1:])) * self.dtype.itemsize
        self.fd, self.read = os.open(path, os.O_RDONLY), 0

    def __len__(self):
        return self.shape[0]

    def get(self, start, stop):
        stop = min(stop, len(self))
        b = os.pread(self.fd, (stop - start) * self.row, self.offset + start * self.row)
        self.read += len(b)
        if self.read > 100e6:
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED); self.read = 0
        return np.frombuffer(b, self.dtype).reshape((stop - start,) + self.shape[1:])


def chunks(role, size=100):
    """Stream games in small groups so memory stays bounded."""
    games = read(OUT / f'{role}_complete.json')['games']
    for i in range(0, len(games), size):
        parts, group = {}, []
        for j, g in enumerate(games[i:i + size], i):
            with np.load(OUT / 'data' / role / (g + '.npz')) as d:
                for k in d.files:
                    parts.setdefault(k, []).append(d[k])
                group += [j] * len(d['x'])
        a = {k: np.concatenate(v) for k, v in parts.items()}
        a['game'] = np.asarray(group, np.int32)
        yield a


def hand_model():
    import tensorflow as tf
    study = OUT.parent / 'plain_river1000_20261222'
    sel = read(study / 'models_frozen.json')['selected']
    assert sel['config'] == 'river'
    f = tf.saved_model.load(str(study / 'models/river' / str(sel['seed']) / 'saved_model')).signatures['serving_default']

    def run(x, extra):
        g = np.concatenate([x.astype(np.float32), extra[:, :20]], 1)
        return np.concatenate([f(public_features=tf.constant(g[i:i + 1024]))['count_probabilities'].numpy()
                               for i in range(0, len(g), 1024)])
    return run


def features(x, extra, events, hand):
    """Return (F, columns). Column groups let variants zero information they may not use."""
    n = len(x)
    x = x.astype(np.float32)
    out, names = [], []

    def add(name, v):
        v = np.asarray(v, np.float32)
        if v.ndim == 3:
            v = v[..., None]
        out.append(np.broadcast_to(v, (n, 3, 34, v.shape[-1])))
        names.extend([name] * v.shape[-1])

    def per_opponent(name, v):  # [n,3,k]
        add(name, np.broadcast_to(np.asarray(v, np.float32)[:, :, None, :], (n, 3, 34, v.shape[-1])))

    def common(name, v):  # [n,k]
        per_opponent(name, np.broadcast_to(v[:, None, :], (n, 3, v.shape[-1])))

    own, dora, remaining = x[:, :34], x[:, 34:68], x[:, 355:389]
    starts = (139, 210, 281)
    river = np.stack([x[:, s:s + 34] for s in starts], 1)
    meld = np.stack([x[:, s + 34:s + 68] for s in starts], 1)
    status = np.stack([x[:, s + 68:s + 71] for s in starts], 1)  # melds, riichi, size
    passed = extra[:, 20:122].reshape(n, 3, 34)
    discarded = extra[:, 122:224].reshape(n, 3, 34)
    safe = np.maximum(passed, np.maximum(discarded, river > 0))

    r = around(river)
    add('river_self3', r[..., [0, 3, 6]] / 2)          # genbutsu and suji
    add('river_near', r[..., [1, 2, 4, 5]] / 2)        # the research feature
    add('safe', safe); add('passed', around(passed)[..., [0, 3, 6]])
    add('discarded', around(discarded)[..., [0, 3, 6]])
    seven = lambda v: np.broadcast_to(around(v)[:, None], (n, 3, 34, 7))
    add('remaining', seven(remaining) / 4); add('own', seven(own) / 4); add('dora', seven(dora))
    add('meld', around(meld) / 3)
    onehot = np.zeros((34, 13), np.float32)
    onehot[KIND[:27], KIND[:27] % 9] = 1
    onehot[31:, 9] = 1
    kind = np.broadcast_to(onehot, (n, 3, 34, 13)).copy()
    seat = (np.arange(1, 4)[None] - extra[:, 5].astype(int)[:, None]) % 4
    kind[..., 10] = (KIND[None, None] == 27 + seat[..., None])
    kind[..., 11] = (KIND[None, None] == 27 + extra[:, 4].astype(int)[:, None, None])
    kind[..., 12] = (KIND >= 27) & (KIND < 31)
    add('kind', kind)
    suit = np.where(KIND < 27, KIND // 9, 3)
    by_suit = lambda v: np.stack([v[..., suit == s].sum(-1) for s in range(4)], -1)
    rs, ms = by_suit(river), by_suit(meld)
    total = np.maximum(rs.sum(-1, keepdims=True), 1)
    add('suit', np.stack([(rs / total)[..., suit], (ms / 12)[..., suit]], -1))
    turn = river.sum(-1, keepdims=True)
    per_opponent('state', np.concatenate([status[..., :1] / 4, status[..., 1:2], turn / 18,
        extra[:, 12:16][:, 1:, None], extra[:, 16:20][:, 1:, None], (seat == 0)[..., None],
        rs[..., 3:] / total, ms[..., 3:] / 12, meld[..., 31:].max(-1, keepdims=True) / 3,
        (extra[:, 9:12] - extra[:, 8:9])[..., None] / 30], -1))
    riichi = status[..., 1]
    common('table', np.stack([extra[:, 3] / 70, extra[:, 4], x[:, 68 + 69], riichi.sum(1) / 3,
                             extra[:, 6] / 4, extra[:, 7] / 4], -1))
    # Chronology of the opponent's public discards: recency, early discards, hand-cut rate.
    ev = events.astype(np.int64)
    recent = np.zeros((n, 3, 34), np.float32); early = recent.copy(); after = recent.copy()
    cut = np.zeros((n, 3, 2), np.float32)
    row = np.arange(n)
    for o in range(3):
        d = (ev[:, :, 0] == o + 1) & (ev[:, :, 1] == 3)
        order = np.cumsum(d, 1); last = order[:, -1:]
        i, j = np.nonzero(d)
        t = ev[i, j, 2] - 1
        np.maximum.at(recent, (i, o, t), 1 / (1 + last[i, 0] - order[i, j]))
        early[i, o, t] += order[i, j] <= 6
        hand_cut = d & ((ev[:, :, 3] & 1) == 0)
        last3 = d & (order > last - 3)
        cut[:, o, 0] = (hand_cut & last3).sum(1) / 3
        cut[:, o, 1] = hand_cut.sum(1) / np.maximum(last[:, 0], 1)
        call = (ev[:, :, 0] == o + 1) & (ev[:, :, 1] == 10)
        after_mask = d & (np.cumsum(call, 1) > 0)
        i, j = np.nonzero(after_mask); after[i, o, ev[i, j, 2] - 1] += 1
    for name, v in (('recent', recent), ('early', early)):
        v = around(v); add(name, v[..., [0, 3, 6]]); add('river_near', v[..., [1, 2, 4, 5]])
    per_opponent('cut', cut)
    # Research model P(0..4) for the tile and the expected counts of its neighbours.
    add('hand', hand); add('hand', around((hand * np.arange(5)).sum(-1)) / 2)
    return np.concatenate(out, -1).astype(np.float16), names


def build(role):
    n = 0
    for g in read(OUT / f'{role}_complete.json')['games']:
        with np.load(OUT / 'data' / role / (g + '.npz')) as d:
            n += len(d['state_index'])
    path = OUT / 'cache'; path.mkdir(exist_ok=True)
    model, memory, start, kept = hand_model(), None, 0, {}
    for a in chunks(role):
        hand = model(a['x'], a['extra'])
        f, names = features(a['x'], a['extra'], a['events'], hand)
        if memory is None:
            memory = (path / f'{role}_f.partial').open('wb')
            np.lib.format.write_array_header_1_0(memory, dict(descr='<f2', fortran_order=False, shape=(n,) + f.shape[1:]))
        memory.write(np.ascontiguousarray(f).tobytes()); start += len(f)
        memory.flush(); os.fsync(memory.fileno()); os.posix_fadvise(memory.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        safe = f[..., names.index('safe')] > 0
        assert not (a['ron'].astype(bool) & safe).any(), 'furiten hard rule contradicted by labels'
        rows = dict(ron=a['ron'], candidates=a['candidates'], union=a['union'], game=a['game'],
                    use=~safe & ((a['x'][:, :34] + a['x'][:, 355:389]) > 0)[:, None])
        if role != 'train':
            rows.update(riichi=a['x'][:, [139 + 69, 210 + 69, 281 + 69]], shanten=a['shanten'], hand=hand,
                        extra=a['extra'][:, :20], x=a['x'])
        for k, v in rows.items():
            kept.setdefault(k, []).append(v)
    assert start == n
    memory.close(); os.replace(path / f'{role}_f.partial', path / f'{role}_f.npy')
    kept = {k: np.concatenate(v) for k, v in kept.items()}
    save(path / 'columns.json', names)
    with (path / f'{role}_y.partial').open('wb') as h:
        np.savez(h, **kept); h.flush(); os.fsync(h.fileno())
    os.replace(path / f'{role}_y.partial', path / f'{role}_y.npz')
    c = kept['candidates'].astype(bool)
    print(role, 'positions', n, 'features', len(names), 'candidates', c.sum(), 'dangerous', kept['union'][c].sum(),
          'rate', round(float(kept['union'][c].mean()), 4), flush=True)


if __name__ == '__main__':
    for role in sys.argv[1:]:
        build(role)
