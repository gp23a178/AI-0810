"""変換した牌譜から、人間の牌譜と同じ関数で入力と正解を作る。1局＝1ファイル（4人の視点をまとめる）。python extract.py 変換zip 作業フォルダ"""
import sys, json, os, zipfile, hashlib; sys.path[:0] = ['..', '../history_joint2000', '../../..']
from pathlib import Path; import inspect, re, numpy as np
import pifw_ron_arrow_audit as audit; from data import extract
KUIKAE = [0]                                                                  # engineは喰い替えを許すので、その確認だけ数えて通す
src = inspect.getsource(audit.replay); old = "raise AssertionError('Recorded discard violates kuikae restriction')"; assert src.count(old) == 1; audit.KUIKAE = KUIKAE; exec(src.replace(old, 'KUIKAE[0] += 1'), audit.__dict__)
FIX = {}
def shorten(g, why):
    v = g['views'][0]; x = zipfile.ZipFile(v['source_zip']).read(v['member']).decode()
    if why == 'フリテンのロン': assert x.count('<AGARI') == 1; x = re.sub(r'<AGARI [^>]*/>', '<RYUUKYOKU/>', x)
    else:
        t = list(re.finditer(r'<[TUVW]\d+/>', x)); assert len(t) > 70 and re.search(r'<N ', x) and '<AGARI' not in x; x = x[:t[-1].start()] + '<RYUUKYOKU/></mjloggm>'
    b = x.encode(); p = (W / 'fixed' / f"{g['round']}_{len(FIX[g['round']])}.zip").resolve(); p.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(p, 'w') as z: z.writestr(v['member'], b)
    for v in g['views']: v['source_zip'] = str(p); v['xml_sha256'] = hashlib.sha256(b).hexdigest()
G = json.load(open(sys.argv[1] + '.json')); W = Path(sys.argv[2]); (W / 'data/final').mkdir(parents=True, exist_ok=True); bad = []; ok = []; n = ron = 0
for g in G:
    A = None
    for cut in range(6):                                                      # 規則の違いで読めない局は、余分に引いた末尾だけ切る／フリテンのロンは和了なしにする
        k = KUIKAE[0]
        try: A = [extract(v, 100, False) for v in g['views']]; break
        except Exception as e:
            KUIKAE[0] = k; e = repr(e)
            if '局面が対応範囲外です' in e: why = 'カンのあとの余分なツモ'
            elif 'Oracle rejects recorded ron' in e: why = 'フリテンのロン'
            else: bad.append((g['round'], e[:250])); break
            FIX.setdefault(g['round'], []).append(why); shorten(g, why)
    if A is None: bad.append((g['round'], '直しきれない')) if g['round'] not in dict(bad) else None; continue
    assert [m['observer'] for _, m in A] == [0, 1, 2, 3]; a = {k: np.concatenate([x[k] for x, _ in A]) for k in A[0][0]}; ron += A[0][1]['counts'].get('recorded_ron_verified', 0)
    with open(W / f"data/final/{g['round']}.npz", 'wb') as f: np.savez_compressed(f, **a)
    ok.append(g['round']); n += len(a['x'])
json.dump(dict(errors=bad, games=ok, fixed=FIX), open(W / 'final_complete.json', 'w'), ensure_ascii=False, indent=1); print(len(ok), '局', n, '局面', '記録されたロンを合法と確認', ron, '喰い替え（4視点の延べ）', KUIKAE[0], '読み取り不能', bad, '規則の違いを直した局', len(FIX), FIX)
