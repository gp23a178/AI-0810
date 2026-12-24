import sys; sys.path.insert(0, '../all_models20_20261224')
import core; from pathlib import Path; core.HERE = Path.cwd()
src = Path('../all_models20_20261224/select_final.py').read_text().replace('Random(20261224)', 'Random(2026122403)').replace('for p in (RON, BASE, PHASE):', "for p in (RON, BASE, PHASE, EXP / 'all_models20_20261224', EXP / 'three_stage_20261224'):").replace("save(HERE / 'protocol.json', dict(PROTOCOL, fresh_pool=len(u), used_games=len(used))); ", '')
import json, hashlib
models = {str(s): json.load(open(f'models/{s}/complete.json'))['weights_sha256'] for s in core.SEEDS}
core.save(Path('protocol.json'), dict(models=models, comparison='本研究モデルの手出し・ツモ切りあり（three_stage）となし。未使用400対局、3初期値の平均', primary='あり−なしの平均一致枚数。全体・序盤・中盤・終盤の4比較で調整した同時95%区間、対局単位2000回', stages='序盤=6打牌まで、中盤=7～12、終盤=13以降', stopping='調整用の対局で悪化した周で停止、最良の周を使用'))
exec(compile(src, 'select_final', 'exec'))
