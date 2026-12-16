from pathlib import Path
import importlib.util,hashlib,time,os
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cnn_pilot',OUT.parent/'quick_rank_cnn100/run.py')
cnn=importlib.util.module_from_spec(spec);spec.loader.exec_module(cnn)
from common import read,save
from evaluate import temperature
import sys
sys.path.insert(0,str(OUT))
from particles import game_candidates

def main():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    old=cnn.quick.OLD;game=read(old/'datasets.json')['calibration'][0];name=game['game_id']+'.npz'
    with np.load(old/'data/calibration'/name) as d,np.load(old/'predictions/calibration/history_joint'/name) as p:
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'2026121203:{game["game_id"]}'.encode()).digest()[:8],'big'))
        ix=np.sort(rng.choice(len(d['x']),32,replace=False));data={k:d[k][ix] for k in ('x','extra','events')};states=d['state_index'][ix]
        data['base']=temperature(p['p'][ix],read(old/'probability_calibration.json')['history_joint']['count_temperature'])
    data['x']=data['x'].astype(np.float32);f=cnn.features(data);prob=[]
    for seed in cnn.SEEDS:
        fn=tf.saved_model.load(str(OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(seed)/'saved_model')).signatures['serving_default']
        prob.append(fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy())
    start=time.monotonic();c,stats=game_candidates(game,states,data['x'][:,-35:-1].astype(int),data['extra'][:,:3].astype(int),np.asarray(prob),cnn.SEEDS)
    seconds=time.monotonic()-start
    save(OUT/'pilot.json',dict(complete=True,game_id=game['game_id'],positions=len(states),seconds=seconds,stats=stats,
        shapes={k:list(v.shape) for k,v in c.items()},private_teacher_not_passed=True))
    print('Pilot seconds',seconds,'stats',stats,flush=True)

if __name__=='__main__':main()
