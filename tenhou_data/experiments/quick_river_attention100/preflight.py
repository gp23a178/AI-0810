"""Public history causality, C identity and D/E conditioning checks before final labels."""
from pathlib import Path
import importlib.util,tempfile,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('history_attention_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha

def main():
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from history import fractions,query_features,RIVER_INDICES
    from head import make_model,PARAMETERS
    spec=importlib.util.spec_from_file_location('old_C_head',run.ABC/'head.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    events=np.zeros((1,256,6),np.uint8);events[0,:4]=[[1,3,5,2,4,2],[1,3,5,1,4,8],[1,3,5,0,4,14],[1,3,4,0,4,7]]
    h=fractions(events);expected=np.array([1/3,0,0,0,1/3,1/3],np.float32)
    assert np.allclose(h[0,0,4,2],expected) and np.allclose(h[0,0,4,1],[0,0,0,0,1,0])
    assert np.allclose(h[0,0,27,[0,1,3,4]],1/6) and np.allclose(h[0,0,8,3],1/6)
    red=events.copy();red[:,:,3]^=2;assert np.array_equal(fractions(red),h)
    hidden=events.copy();hidden[0,8]=[2,2,33,3,4,16];assert np.array_equal(fractions(hidden),h)
    shuffled=events.copy();shuffled[0,:4]=events[0,[2,0,3,1]];assert np.array_equal(fractions(shuffled),h)
    f=dict(t=np.ones((2,3,34,140),np.float32),prior=np.zeros((2,3,34,5),np.float32),base=np.full((2,3,34,5),.2,np.float32))
    f['h']=np.broadcast_to(h,(2,3,34,5,6)).copy();f['q']=query_features(f)
    c=old.make_model('C',run.SEEDS[0]);c({k:f[k] for k in ('t','prior','base')})
    initial=[]
    for config in ('D','E'):
        m=make_model(config,run.SEEDS[0]);m(f);assert m.count_params()==PARAMETERS
        initial.append([v.numpy() for v in m.variables])
        assert all(np.array_equal(a,b) for a,b in zip(m.hidden.get_weights(),c.hidden.get_weights()))
        kernel=np.random.default_rng(123).normal(0,.02,(32,5)).astype(np.float32)
        c.output_layer.set_weights([kernel,np.zeros(5,np.float32)]);m.output_layer.set_weights(c.output_layer.get_weights())
        assert np.allclose(m(f).numpy(),c({k:f[k] for k in ('t','prior','base')}).numpy(),atol=1e-6)
        changed={**f,'q':f['q'].copy()};changed['q'][...,1:]+=.7
        m.history_kernel.assign(np.arange(48,dtype=np.float32).reshape(8,6)/60)
        a=m.attention(f['q']).numpy();b=m.attention(changed['q']).numpy()
        if config=='D':assert np.array_equal(a,b)
        else:assert not np.allclose(a,b)
        nohist={**f,'h':np.full_like(f['h'],1/6)}
        assert np.allclose(m(nohist).numpy(),c({k:f[k] for k in ('t','prior','base')}).numpy(),atol=1e-6)
    # D/E common initial parameters, prior to the temporary perturbations above.
    assert all(np.array_equal(a,b) for a,b in zip(initial[0],initial[1]))
    import analysis
    from analysis import analyze,report
    old_run_out,old_analysis_out=run.OUT,analysis.OUT
    x=np.zeros((4,len(run.quick.FEATURES)),np.float32);x[:,-35:-1]=4
    extra=np.zeros((4,224),np.float32);extra[:,:3]=13;y=np.zeros((4,3,34),np.uint8);y[:,:,:13]=1
    data=dict(x=x,extra=extra,events=np.zeros((4,256,6),np.uint8),y=y,game=np.arange(4));p=np.full((4,3,34,5),.2,np.float32)
    with tempfile.TemporaryDirectory(prefix='river_attention_preflight_') as directory:
        run.OUT=Path(directory);analysis.OUT=Path(directory);(run.OUT/'predictions').mkdir();path=run.OUT/'p.npz';np.savez_compressed(path,p=p)
        v=run.score_task('synthetic',path,data,4);scored=[];fits={};times={}
        for config in ('A','B','C','D','E','cnn'):
            for seed in run.SEEDS:
                key=f'{config}_{seed}';scored.append(dict(v,key=key));fits[key]=dict(best_epoch=1,parameters=4725 if config in ('D','E') else 4677,history_kernel=np.zeros((8,6)).tolist());times[key]=.001
        scored.append(dict(v,key='base'));r=analyze(scored,data,[{}]*4,fits,dict(config='E',seed=run.SEEDS[0]),times);report(r)
        assert r['probability_sets']==19 and r['decoded_prediction_sets']==38 and len(r['primary_contrasts'])==3
    run.OUT=old_run_out;analysis.OUT=old_analysis_out
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),head_sha256=sha(OUT/'head.py'),history_sha256=sha(OUT/'history.py'),analysis_sha256=sha(OUT/'analysis.py'),
        uniform_weights_recover_C=True,C_initial_hidden_weights_identical=True,DE_initial_weights_identical=True,D_query_independent=True,E_query_dependent=True,
        public_categories_correct=True,hidden_draw_content_ignored=True,red_flag_separate=True,suit_boundaries_respected=True,no_history_recovers_C=True,
        aggregation_38_prediction_sets=True,parameters=4725,no_final_labels_opened=True))
    print('D/E preflight passed',flush=True)

if __name__=='__main__':main()
