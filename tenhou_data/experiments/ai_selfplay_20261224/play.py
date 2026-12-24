"""engineのAI同士の対局を1局ずつ動かし、1手ごとの盤面をそのまま記録する。engineは変更しない。
使い方：python -B play.py 局数 出力フォルダ [AI番号=6(IIG)] [1手のミリ秒=500]"""
import subprocess, sys, os, re, json, time, tempfile
from pathlib import Path
ENGINE = '/home/p-user/gp23a178/pifw_engine/bin/pifw'
n, out = int(sys.argv[1]), Path(sys.argv[2]).resolve(); ai = sys.argv[3] if len(sys.argv) > 3 else '6'; ms = sys.argv[4] if len(sys.argv) > 4 else '500'
out.mkdir(parents=True, exist_ok=True)
for r in range(n):
    f = out / f'round_{r:04d}.json'
    if f.exists(): continue
    w = Path(tempfile.mkdtemp(prefix='run_', dir=out)); t0 = time.time()
    # HOMEを空フォルダにして、engine付属の古い手牌予測を起動させない
    p = subprocess.Popen(['stdbuf', '-oL', ENGINE, '-cx'], cwd=w, env={**os.environ, 'HOME': str(w)}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
    log = []
    def send(cmd):
        p.stdin.write(cmd + '\n'); p.stdin.flush()
    def wait(public=False):
        a = []
        while True:
            l = p.stdout.readline()
            if not l: raise RuntimeError('engineが停止:\n' + ''.join((log + a)[-40:]))
            a.append(l)
            if (l[:1] in '{?' if public else l.rstrip() == '='): log.extend(a); return ''.join(a)
    def dump():
        k = w / 'koma_data.txt'; k.unlink(missing_ok=True); send('showboard'); wait(); send('mahjong_public_observation 1P'); wait(True); return k.read_text()
    send(f'clear_board gm 9 bs 1 1 pn 4 fp 0 ai {ai} lv 2 dp {ms} mo 0 md 2'); wait(); states = [dump()]; moves = []; nxt = 1; end = None
    while len(moves) < 1000:
        t = time.time(); send(f'genmove {nxt}P'); a = wait(); states.append(dump()); moves.append([nxt, round(time.time() - t, 3)])
        if 'エラー' in a or 'Error' in a: end = 'error'; break
        m = re.search(r'次のプレイヤ: (\d)P', a); e = re.search(r'End\(([^)]*)\) *(.*)', a)
        if e: end = e.group(0).strip(); break
        nxt = int(m.group(1))
    try: send('quit'); p.stdin.close(); p.wait(10)
    except Exception: p.kill()
    f.write_text(json.dumps(dict(ai=ai, ms=ms, seconds=time.time() - t0, end=end, states=states, moves=moves), ensure_ascii=False)); (out / f'round_{r:04d}.log').write_text(''.join(log))
    for q in w.iterdir(): q.unlink()
    w.rmdir(); print(r, end, len(moves), '手', round(time.time() - t0, 1), '秒', flush=True)
