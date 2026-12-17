"""Synthetic feature, identical initialization and two-decoder aggregation checks."""
from pathlib import Path
import importlib.util,tempfile
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('neighborhood_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha

def main():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from head import feature_mask,make_model,PARAMETERS
    assert [int(feature_mask(c).sum()) for c in 'ABC']==[40,41,45]
    x=np.zeros((1,len(run.quick.FEATURES)),np.float32);base=np.full((1,3,34,5),.2,np.float32)
    start=run.quick.FEATURES.index('seat1_river_1');x[0,start:start+9]=np.arange(9)%5
    f=run.visible.methods.structure(x,base)
    assert np.allclose(f[0,0,4,12:16],x[0,start+np.array([2,3,5,6])]/4)
    assert f[0,0,4,33]==x[0,start+4]/4
    assert np.all(f[0,0,27,12:16]==0) and f[0,0,8,14]==0 and f[0,0,9,13]==0
    sample=dict(t=np.ones((2,3,34,140),np.float32),prior=np.zeros((2,3,34,5),np.float32),base=np.full((2,3,34,5),.2,np.float32))
    initials=[]
    for c in 'ABC':
        model=make_model(c,run.SEEDS[0]);p=tf.exp(model(sample)).numpy();assert model.count_params()==PARAMETERS and np.allclose(p,.2)
        initials.append([v.numpy() for v in model.variables])
    assert all(np.array_equal(a,b) for j in (1,2) for a,b in zip(initials[0],initials[j]))
    # Score all saved fields, then exercise every A/B/C/CNN/base aggregation path.
    from analysis import analyze,report
    import analysis
    x=np.zeros((4,len(run.quick.FEATURES)),np.float32);x[:,-35:-1]=4
    extra=np.zeros((4,224),np.float32);extra[:,:3]=13;events=np.zeros((4,256,6),np.uint8)
    y=np.zeros((4,3,34),np.uint8);y[:,:,:13]=1
    data=dict(x=x,extra=extra,events=events,y=y,game=np.arange(4));p=np.full((4,3,34,5),.2,np.float32)
    original_run_out,original_analysis_out=run.OUT,analysis.OUT
    with tempfile.TemporaryDirectory(prefix='river_neighborhood_preflight_') as directory:
        run.OUT=Path(directory);analysis.OUT=Path(directory);(run.OUT/'predictions').mkdir()
        path=run.OUT/'p.npz';np.savez_compressed(path,p=p);v=run.score_task('synthetic',path,data,4)
        scored=[];fits={};times={}
        for c in ('A','B','C','cnn'):
            for s in run.SEEDS:
                key=f'{c}_{s}';scored.append(dict(v,key=key));fits[key]=dict(best_epoch=1);times[key]=.001
        scored.append(dict(v,key='base'))
        r=analyze(scored,data,[{}]*4,fits,dict(config='C',seed=run.SEEDS[0]),times);report(r)
        assert len(r['models'])==6 and r['probability_sets']==13 and r['decoded_prediction_sets']==26 and len(r['primary_contrasts'])==3
        assert all(m['over_size_count']==0 for m in r['models'].values())
    run.OUT=original_run_out;analysis.OUT=original_analysis_out
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),head_sha256=sha(OUT/'head.py'),analysis_sha256=sha(OUT/'analysis.py'),
        active_features=[40,41,45],identical_initial_weights=True,parameters=PARAMETERS,river_center_and_offsets_correct=True,suit_and_honor_boundaries_correct=True,
        both_decoders_same_physical_constraints=True,aggregation_26_prediction_sets=True,no_final_labels_opened=True))
    print('A/B/C preflight passed',flush=True)

if __name__=='__main__':main()
