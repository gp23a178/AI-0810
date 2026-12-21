"""Isolated per-model scoring process; durable predictions can be resumed."""
import os,sys,time
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
def main(key):
    directory=OUT/'predictions';directory.mkdir(exist_ok=True);path=directory/(key+'.npz');meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        assert sha(path)==read(meta)['sha256'];print('restored',key);return
    frozen=read(OUT/'models_frozen.json');evaluation=read(OUT/'evaluation_frozen.json')
    assert sha(Path(__file__))==evaluation['score_one_sha256']
    old=legacy();data=load_public_role('final');features=load_features('final');ng=50
    start=time.perf_counter()
    if key=='frozen_base':p=features['base']
    else:
        if key.startswith('previous_cnn_'):
            seed=int(key.split('_')[-1]);model_dir=OUT.parent/'quick_rank_cnn100/models/rank_cnn24'/str(seed)/'saved_model'
        else:
            config,seed=key.rsplit('_',1);model_dir=OUT/'models'/config/seed/'saved_model'
        fn=tf.saved_model.load(str(model_dir)).signatures['serving_default']
        ps=[]
        for i in range(0,len(data['x']),256):
            ps.append(fn(public_features=tf.constant(features['t'][i:i+256]),public_log_prior=tf.constant(features['prior'][i:i+256]),frozen_probabilities=tf.constant(features['base'][i:i+256]))['count_probabilities'].numpy())
        p=np.concatenate(ps)
    inference_seconds=time.perf_counter()-start
    start=time.perf_counter();h,base_rows,strata=old.evaluate_one(p,data,data['game'],ng)
    assert np.all(p[features['prior']<=-1e8]==0)
    rows=np.zeros((ng,17));rows[:,:8]=base_rows;cm=np.zeros((ng,5,5),np.int64);cal=np.zeros((ng,4,7,4),float)
    tails=np.flip(np.cumsum(np.flip(p[...,1:],-1),-1),-1);y=data['y'].astype(int);hh=h.astype(int)
    for gi in range(ng):
        use=data['game']==gi;yy=y[use];hand=hh[use]
        miss=np.maximum(yy-hand,0);surplus=np.maximum(hand-yy,0);first=((yy>0)&(hand==0)).sum()
        rows[gi,8:]=[first,miss.sum()-first,(surplus*(yy==0)).sum(),miss.sum(),surplus.sum(),(yy>=2).sum(),(hand>=2).sum(),(yy>=3).sum(),(hand>=3).sum()]
        np.add.at(cm[gi],(yy.reshape(-1),hand.reshape(-1)),1)
        for k in range(4):
            q=tails[use,...,k];actual=yy>=k+1
            for bi,(lo,hi) in enumerate(zip([0,.05,.1,.2,.4,.6,.8],[.05,.1,.2,.4,.6,.8,1.000001])):
                chosen=(q>=lo)&(q<hi)
                cal[gi,k,bi]=[chosen.sum(),q[chosen].sum(),actual[chosen].sum(),((q[chosen]-actual[chosen])**2).sum()]
    tmp=path.with_suffix('.partial.npz')
    with tmp.open('wb') as out:np.savez_compressed(out,p=p,hands=h,game_metrics=rows,stratum_metrics=strata,count_confusion=cm,calibration_game=cal);out.flush();os.fsync(out.fileno())
    os.replace(tmp,path);save(meta,dict(sha256=sha(path),inference_seconds=inference_seconds,allocation_and_metrics_seconds=time.perf_counter()-start,positions=len(data['x']),score_source_sha256=sha(Path(__file__))))
    print('scored',key,float(rows[:,0].sum()/rows[:,1].sum()),flush=True)
if __name__=='__main__':main(sys.argv[1])
