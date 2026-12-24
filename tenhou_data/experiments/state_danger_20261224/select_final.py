import sys; sys.path.insert(0, '../all_models20_20261224')
import core; from pathlib import Path; core.HERE = Path.cwd()
src = Path('../all_models20_20261224/select_final.py').read_text().replace('Random(20261224)', 'Random(2026122404)').replace('for p in (RON, BASE, PHASE):', "for p in (RON, BASE, PHASE, EXP / 'all_models20_20261224', EXP / 'three_stage_20261224', EXP / 'cut_compare_20261224'):").replace("save(HERE / 'protocol.json', dict(PROTOCOL, fresh_pool=len(u), used_games=len(used))); ", '')
import json, hashlib
exec(compile(src, 'select_final', 'exec'))
