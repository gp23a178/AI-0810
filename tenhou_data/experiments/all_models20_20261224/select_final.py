"""最終評価の400対局のIDだけを決める（正解はまだ作らない）。"""
from core import *
import random, csv
sys.path.insert(0, str(EXP / 'history_joint2000')); sys.path.insert(0, str(ROOT))
import pifw_ron_compare_plain_river as M, pifw_ron_arrow_audit as audit
if not (HERE / 'datasets.json').exists():
    inv = read(M.INVENTORY)['games']; used, hashes, _ = M.historical_usage(HERE); hashes.update(g['xml_sha256'] for g in inv if g['game_id'].lower() in used); left = used - {g['game_id'].lower() for g in inv}
    with (ROOT / 'tenhou_data/converted/after/logs_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['game_id'].lower() in left: left.discard(r['game_id'].lower()); hashes.add(audit.digest(audit.xml_bytes(M.normalized_game(r))))
    u = {}
    for g in inv:
        if g['game_id'].lower() in used or g['xml_sha256'] in hashes or g['starting_rank_code'] not in (18, 19) or int(g['go_type']) & 20: continue
        u.setdefault(g['xml_sha256'], M.normalized_game(g))
    chosen = random.Random(20261224).sample(list(u.values()), 400); ids = {g['game_id'] for g in chosen}; assert len(ids) == 400
    for p in (RON, BASE, PHASE):
        if (p / 'datasets.json').exists():
            for r, gs in read(p / 'datasets.json').items():
                if isinstance(gs, list): assert not ids & {g['game_id'] for g in gs if isinstance(g, dict)}
    save(HERE / 'datasets.json', dict(final=chosen)); save(HERE / 'protocol.json', dict(PROTOCOL, fresh_pool=len(u), used_games=len(used))); print('未使用', len(u), '使用済み', len(used), '選んだ対局 400')
