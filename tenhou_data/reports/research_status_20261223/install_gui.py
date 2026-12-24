"""Apply only the reviewed panel, aborting if the original has changed."""
from pathlib import Path
import hashlib
import json

OUT = Path(__file__).resolve().parent
meta = json.loads((OUT/'gui_change.json').read_text(encoding='utf-8'))
verification = json.loads((OUT/'実装確認.json').read_text(encoding='utf-8'))
assert verification['unity_compilation_passed'], 'Compile the prepared source first.'
target = Path(meta['target'])
assert target == Path('D:/home/gp23a178/pifw_gui/Assets/mahjong/MahjongPredictionPanel.cs')
sha = lambda value: hashlib.sha256(value).hexdigest()
assert sha(target.read_bytes()) == meta['original_sha256'], 'The original panel changed; stop.'
prepared = (OUT/'MahjongPredictionPanel.cs').read_bytes()
assert sha(prepared) == meta['prepared_sha256']
target.write_bytes(prepared)
assert sha(target.read_bytes()) == meta['prepared_sha256']
meta.update(installed=True, installed_sha256=sha(target.read_bytes()),
            unity_compilation_passed=True, unity_runtime_tested=False)
(OUT/'gui_change.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
print('Applied the compiled panel. Backup and diff remain in the report directory.')
