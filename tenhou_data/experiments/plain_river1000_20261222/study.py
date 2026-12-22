from pathlib import Path
import sys,os,time,importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];PREV=OUT.parent/'riichi_anchor1000_20261221';OLD=OUT.parent/'history_joint2000'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(ROOT))
from common import read,save,sha,fsync,baseline_hashes
START=1797922498.0220454;SEED=2026122209;SEEDS=(2026121301,2026121302,2026121303)
CONFIGS=('plain','river');NAMES={'plain':'標準・全結合NN','river':'周辺河特徴・全結合NN'}
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def status(stage,**kw):
 v=dict(stage=stage,timestamp=time.time(),elapsed_seconds=time.time()-START,pid=os.getpid());v.update(kw);save(OUT/f'status_{os.getpid()}.json',v);print(stage,kw,flush=True)
def data(role):
 p=(PREV if role in ('train','development') else OUT)/'cache'/role
 a={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('x','extra','y','game')}
 a['g']=np.concatenate([a['x'].astype(np.float32),a['extra'][:,:20]],1);return a
def legacy():return module('plain_scoring_legacy',OUT.parent/'quick_rank_cnn100/run.py')
