"""Isolated 60-minute local/global hand study; legacy artifacts read-only."""
from pathlib import Path
import importlib.util
import os,sys,time
from datetime import datetime,timezone
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
OLD=OUT.parent/'history_joint2000'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(ROOT))
from common import read,save,sha,fsync,baseline_hashes
START=1797764411.6266572
DEADLINE=START+3600
SEED=2026122011
SEEDS=(2026121301,2026121302,2026121303)
NAMES={'none':'追加の牌連携なし','local':'近い牌の連携','global':'広域の牌連携','both':'近隣＋広域の連携'}

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def legacy(): return load_module('lg_legacy_cnn',OUT.parent/'quick_rank_cnn100/run.py')

def status(stage,**kw):
    obj=dict(stage=stage,time=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-START,remaining_seconds=DEADLINE-time.time(),**kw)
    save(OUT/'status.json',obj);print(stage,kw,flush=True)

def remaining(): return DEADLINE-time.time()

def load_public_role(role):
    with np.load(OUT/f'{role}_public.npz') as d: return {k:d[k] for k in d.files}

def load_features(role):
    with np.load(OUT/f'{role}_features.npz') as d: return {k:d[k] for k in d.files}
