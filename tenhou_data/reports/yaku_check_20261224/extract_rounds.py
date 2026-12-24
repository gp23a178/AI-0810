"""牌譜から、各局・各プレイヤーの「鳴き・打牌ごとの公開情報」と和了役を取り出す。"""
import sys, json, pickle, time, xml.etree.ElementTree as ET; from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT)]
import pifw_ron_arrow_audit as audit
def meld(m):
    if m & 4:                                                    # チー
        t = (m >> 10) // 3; b = t // 7 * 9 + t % 7; return 'chi', [(b + i) * 4 + ((m >> s) & 3) for i, s in enumerate((3, 5, 7))]
    if m & 24:                                                   # ポン・加槓
        t = (m >> 9) // 3; u = (m >> 5) & 3; four = [t * 4 + i for i in range(4)]; return ('kakan', four) if m & 16 else ('pon', [q for q in four if q != t * 4 + u])
    t = (m >> 8) // 4; return ('minkan' if m & 3 else 'ankan'), [t * 4 + i for i in range(4)]
def rounds(xml):
    out = []; cur = None
    for e in ET.fromstring(xml):
        k = e.tag
        if k == 'INIT':
            seed = [int(v) for v in e.get('seed').split(',')]; cur = dict(wind=seed[0] // 4, oya=int(e.get('oya')), hand=[{int(v) for v in e.get(f'hai{p}').split(',')} for p in range(4)], melds=[[] for _ in range(4)], disc=[[] for _ in range(4)], log=[[] for _ in range(4)], win=[]); out.append(cur)
        elif k[0] in 'TUVW' and k[1:].isdigit(): cur['hand']['TUVW'.index(k[0])].add(int(k[1:]))
        elif k[0] in 'DEFG' and k[1:].isdigit():
            p = 'DEFG'.index(k[0]); t = int(k[1:]); cur['hand'][p].remove(t); cur['disc'][p].append(t // 4)
            if cur['melds'][p]: snap(cur, p)
        elif k == 'N':
            p = int(e.get('who')); kind, ts = meld(int(e.get('m')))
            if kind == 'kakan':
                i = next(i for i, (a, b) in enumerate(cur['melds'][p]) if a == 'pon' and b[0] // 4 == ts[0] // 4); cur['hand'][p] -= set(ts); cur['melds'][p][i] = (kind, ts)
            else: cur['hand'][p] -= set(ts); cur['melds'][p].append((kind, ts))
            snap(cur, p)
        elif k == 'AGARI':
            p = int(e.get('who')); hai = {int(v) for v in e.get('hai').split(',')}; machi = int(e.get('machi')); mine = cur['hand'][p] | {machi}
            assert mine == hai, '和了時の手牌が記録と一致'; assert sorted(sorted(meld(int(v))[1]) for v in e.get('m', '').split(',') if v) == sorted(sorted(b) for _, b in cur['melds'][p]), '鳴きが記録と一致'
            y = [int(v) for v in e.get('yaku', '').split(',')[::2] if v] + [int(v) for v in e.get('yakuman', '').split(',') if v]; cur['win'].append((p, y))
    return out
def snap(cur, p):
    ms = [(a, b[0] // 4 if a != 'chi' else min(b) // 4) for a, b in cur['melds'][p]]; cnt = [0] * 34
    for t in cur['hand'][p]: cnt[t // 4] += 1
    cur['log'][p].append((ms, list(cur['disc'][p]), cnt))
if __name__ == '__main__':
    games = json.load(open(ROOT / 'tenhou_data/experiments/ron_direct4000_20261223/datasets.json'))['train']; a, b = int(sys.argv[1]), int(sys.argv[2]); t = time.time(); R = []; bad = []
    for i, g in enumerate(games[a:b], a):
        try: r = rounds(audit.xml_bytes(g))
        except AssertionError as x: bad.append((g['game_id'], str(x))); continue
        for c in r: c.pop('hand'); c.pop('melds'); c.pop('disc'); c['game'] = i
        R += r
    pickle.dump(R, open(sys.argv[3], 'wb')); print(b - a, '対局', len(R), '局', '和了', sum(len(c['win']) for c in R), '記録と不一致', len(bad), bad[:3], round(time.time() - t, 1), '秒')
