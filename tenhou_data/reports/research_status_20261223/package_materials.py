from pathlib import Path
import json
import shutil
import zipfile

OUT = Path(__file__).resolve().parent
DELIVERY = Path('C:/Users/p-user/.codex/visualizations/2026/12/23/01a2a1b9-93c4-7b72-ab81-183c509a00ea/research-materials')
DELIVERY.mkdir(parents=True, exist_ok=True)
files = [OUT/name for name in ('研究の現状とレジュメ用説明.md', '図の貼付文.md',
    '入力410項目一覧.csv', '入力教師データ実例.json', '画像と進行度の対応.json',
    '資料根拠の確認.json', '実装確認.json', 'gui_change.json')]
files += sorted((OUT/'figures').glob('*.png')) + sorted((OUT/'figures').glob('*.svg'))
assert len(files) == 18
for source in files:
    target = DELIVERY/source.relative_to(OUT)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
archive = DELIVERY/'レジュメ用資料一式.zip'
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for source in files:
        z.write(source, source.relative_to(OUT).as_posix())
print(str(archive))
print('Packaged files:', len(files))
