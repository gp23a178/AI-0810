from pathlib import Path
import os,sys,time,importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2];OLD=OUT.parent/'history_joint2000'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(ROOT))
from common import read,save,sha,fsync,baseline_hashes
START=1797855825.3675573
SEED=2026122117
SEEDS=(2026121301,2026121302,2026121303)
CONFIGS=('control','anchor')
NAMES={'control':'標準CNN・追加学習1000対局','anchor':'立直前後区別CNN・追加学習1000対局'}
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def legacy():return module('anchor_legacy',OUT.parent/'quick_rank_cnn100/run.py')
def status(stage,**kw):
 d=dict(stage=stage,timestamp=time.time(),elapsed_seconds=time.time()-START,pid=os.getpid(),**kw)
 save(OUT/f'status_{os.getpid()}.json',d);print(stage,kw,flush=True)
def arrays(role):
 p=OUT/'cache'/role
 return {k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('t','prior','base','y','x','extra','events','game','known')}
def features(a,ix):return {k:np.asarray(a[k][ix],np.float32) for k in ('t','prior','base')}
