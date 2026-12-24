"""Small, durable records used after intentionally pruning regenerable artifacts."""
import hashlib,json,shutil,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RECORDS=ROOT/'tenhou_data/maintenance/2026-12-04'

def completed_model(directory):
    directory=Path(directory)
    if not (directory/'model.json').exists():return False
    manifest=json.loads((directory/'model.json').read_text())
    history=json.loads((directory/'history.json').read_text())
    expected=manifest.get('calibration_epochs',manifest['epochs'])
    if len(history['loss'])!=expected:raise ValueError('Incomplete saved-model history: '+str(directory))
    for name in ['tehai_yosoku.keras','saved_model/saved_model.pb']:
        if not (directory/name).is_file() or not (directory/name).stat().st_size:
            raise ValueError('Incomplete saved model: '+str(directory/name))
    variables=directory/'saved_model/variables'
    if not (variables/'variables.index').is_file() or not list(variables.glob('variables.data-*')):
        raise ValueError('Incomplete SavedModel variables: '+str(variables))
    return True

def cache_metadata_for_verification(path):
    """Only verification may read archived markers; training must rebuild actual arrays."""
    path=Path(path)
    if path.exists():return json.loads(path.read_text())
    completed=RECORDS/'cleanup_completed.json'
    plan=RECORDS/'cleanup_plan.json'
    if not completed.exists() or not json.loads(completed.read_text()).get('complete'):
        raise FileNotFoundError(path)
    for target in json.loads(plan.read_text())['targets']:
        if target['kind']!='cache':continue
        root=ROOT/target['path']
        if path==root: key=path.name
        elif path.is_relative_to(root):key=str(path.relative_to(root))
        else:continue
        record=RECORDS/'cache_metadata'/(hashlib.sha256(target['path'].encode()).hexdigest()[:12]+'.json')
        data=json.loads(record.read_text())['sidecars']
        if key in data:return data[key]
    raise FileNotFoundError('Missing cache metadata, not an intentionally recorded cleanup: '+str(path))

def retired_model(name):
    path=RECORDS/'retired_models'/name/'record.json'
    return json.loads(path.read_text()) if path.exists() else None

def archived_comparison(names,directory):
    from pifw_tehai_yosoku import model_path
    missing=[n for n in names if not (model_path(n)/'model.json').exists()]
    if not missing:return False
    if not all(retired_model(n) for n in missing):raise FileNotFoundError('Missing models: '+', '.join(missing))
    report=Path(directory)/'comparison_report.txt'
    if not report.exists():raise FileNotFoundError(report)
    print('容量整理で旧モデルを削除済みのため再評価は行っていません。保存済みの比較結果を表示します。')
    print(report.read_text(encoding='utf-8'))
    return True

def require_free_space(directory,additional_bytes):
    """Check the physical host volume when its WSL mapping has been recorded."""
    directory=Path(directory)
    while not directory.exists():directory=directory.parent
    location=ROOT/'tenhou_data/maintenance/storage_location.json'
    volume=directory;reserve=512*1024**2
    if location.exists():
        setting=json.loads(location.read_text())
        if setting['workspace']==str(ROOT) and os.stat(directory).st_dev==os.stat(ROOT).st_dev:
            volume=Path(setting['host_mount']);reserve=setting['minimum_free_bytes']
    available=shutil.disk_usage(volume).free
    if available < additional_bytes+reserve:
        raise OSError(f'キャッシュ用空き容量が不足: {volume} 空き{available/1024**3:.2f}GiB、追加予定{additional_bytes/1024**3:.2f}GiB、確保する余裕{reserve/1024**3:.2f}GiB。先に容量整理または保存先変更を行ってください。')
