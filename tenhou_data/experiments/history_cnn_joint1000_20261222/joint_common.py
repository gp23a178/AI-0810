from pathlib import Path
import os,sys,time,importlib.util
import numpy as np
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
PREV=OUT.parent/'riichi_anchor1000_20261221';OLD=OUT.parent/'history_joint2000'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(ROOT))
from common import read,save,sha,fsync,baseline_hashes
START=1797892127.408364;SEED=2026122201;SEEDS=(2026121301,2026121302,2026121303)
CONFIGS=('frozen','joint')
NAMES={'frozen':'履歴固定＋CNN追加学習','joint':'履歴とCNNの一体追加学習'}
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def legacy():return module('joint_legacy_cnn',OUT.parent/'quick_rank_cnn100/run.py')
def status(stage,**kw):
 d=dict(stage=stage,timestamp=time.time(),elapsed_seconds=time.time()-START,pid=os.getpid());d.update(kw)
 save(OUT/f'status_{os.getpid()}.json',d);print(stage,kw,flush=True)
def arrays(role):
 p=(PREV if role in ('train','development') else OUT)/'cache'/role
 return {k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('t','prior','base','y','x','extra','events','game','known')}
def batch(a,ix,crop=True):
 f={k:np.asarray(a[k][ix],np.float32) for k in ('x','extra','t','prior','base')}
 f['events']=np.asarray(a['events'][ix])
 if crop:
  length=max(1,int((f['events'][:,:,1]!=0).sum(1).max()));f['events']=f['events'][:,:length]
 return f
