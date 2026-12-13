"""Isolated research experiment. Production predictors and weights are read-only."""
import hashlib
import json
import os
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
SEED = 2026120901
EVENTS = 256
TRAIN_POINTS = 128
EVAL_POINTS = 64
VARIANTS = ('counts_aux500', 'counts_aux', 'history_joint', 'history_joint_aux')
NAMES = {
    'counts_aux500': '枚数モデル・500対局・テンパイ／ロン補助学習',
    'counts_aux': '枚数モデル・2000対局・テンパイ／ロン補助学習',
    'history_joint': '打牌履歴Transformer・手牌生成・2000対局',
    'history_joint_aux': '打牌履歴Transformer・手牌生成・テンパイ／ロン補助学習・2000対局',
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    os.fsync(fd); os.close(fd)

def fsync(path):
    with Path(path).open('rb') as f:
        os.fsync(f.fileno())

def baseline_hashes():
    from pifw_tehai_yosoku import model_path
    files = [ROOT/n for n in ('pifw_tehai_yosoku.py', 'pifw_danger.py', 'pifw_live.py',
                              'paifu_csv_henkan.py', 'pifw_ron_arrow_audit.py')]
    files += sorted(p for p in model_path('pifw_research_suit_base500_cal100').rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in files}

def code_hashes():
    return {p.name: sha(p) for p in sorted(OUT.glob('*.py'))}

def require_baseline():
    assert baseline_hashes() == read(OUT/'datasets.json')['baseline_hashes'], 'Production source/model changed'
