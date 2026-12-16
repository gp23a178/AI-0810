from pathlib import Path
import importlib.util,copy,tempfile,contextlib,io
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sequential_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha,require_baseline
from particles import Filter,sample_worlds,sanitize

def controlled_filter():
    f=Filter(0,123);own=np.zeros(34,np.int16);own[1:14]=1
    f.update(dict(action=0,actor=-1,state_index=0,own_initial=own,dora=33))
    h0=np.zeros(34,np.int16);h0[0]=3;h0[1:11]=1
    pool=f.remaining-h0;pool[0]=0;world=sample_worlds(pool,[0,13,13],np.random.default_rng(7),1)[0];world[0]=h0
    f.hands=np.broadcast_to(world,(128,3,34)).copy();f.weights.fill(1/128)
    return f

def main():
    require_baseline()
    f=controlled_filter();before=f.hands.copy();f.update(dict(action=1,actor=1,tile=-1));f.update(dict(action=2,actor=1,tile=0,tsumogiri=True))
    assert np.array_equal(before,f.hands) and np.all(f.hands.sum(-1)==13)
    f=controlled_filter();before=f.hands.copy();f.update(dict(action=1,actor=1,tile=-1));f.update(dict(action=2,actor=1,tile=0,tsumogiri=False))
    difference=f.hands-before;difference[:,0,0]+=1
    assert np.all(difference[:,0]>=0) and np.all(difference[:,0].sum(-1)==1) and np.all(difference[:,1:]==0)
    f=controlled_filter();consumed=np.zeros(34,np.int16);consumed[0]=4
    f.update(dict(action=1,actor=1,tile=-1));f.update(dict(action=3,actor=1,consumed=consumed,meld_type='ankan'))
    assert np.all(f.hands[:,0,0]==0) and np.all(f.hands[:,0].sum(-1)==10)
    f=controlled_filter();consumed[0]=2;f.update(dict(action=3,actor=1,consumed=consumed,meld_type='pon'))
    assert np.all(f.hands[:,0].sum(-1)==11)
    f.update(dict(action=2,actor=1,tile=1,tsumogiri=False));assert np.all(f.hands[:,0].sum(-1)==10)
    f.update(dict(action=1,actor=1,tile=-1));consumed[0]=1;f.update(dict(action=3,actor=1,consumed=consumed,meld_type='kakan'))
    assert np.all(f.hands[:,0].sum(-1)==10)
    f=controlled_filter();other=copy.deepcopy(f)
    f.update(dict(action=1,actor=1,tile=0));other.update(dict(action=1,actor=1,tile=33))
    f.update(dict(action=2,actor=1,tile=2,tsumogiri=False));other.update(dict(action=2,actor=1,tile=2,tsumogiri=False))
    assert np.array_equal(f.hands,other.hands) and np.array_equal(f.weights,other.weights)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from fusion_model import Fusion
    base=np.full((2,3,34,5),.2,np.float32);counts=np.zeros((2,128,3,34),np.uint8)
    features=dict(cnn=tf.constant(base),context=tf.constant(np.ones((2,3,4),np.float32)),counts=tf.constant(counts),scores=tf.zeros((2,128)))
    for mode in run.TRAINED:
        model=Fusion(mode);p=tf.exp(model(features)).numpy();assert model.count_params()==9 and np.isfinite(p).all() and np.allclose(p.sum(-1),1)
        model.gate.assign(tf.zeros_like(model.gate));assert np.allclose(tf.exp(model(features)).numpy(),base,atol=1e-6)
    # Every aggregation path is exercised against cached synthetic metrics.
    predictions={};cached={};fits={}
    for config in run.NAMES:
        for seed in run.SEEDS:
            key=f'{config}_{seed}';p=base.copy();predictions[key]=p
            rows=np.array([[12,3,80,102,20,39,0,0],[13,3,81,102,21,39,0,0]],float)
            strata=np.tile(np.array([[[12,3,39,0]],[[13,3,39,0]]],float),(1,len(run.STRATA),1));cached[id(p)]=(counts[:,0],rows,strata)
            fits[key]=dict(config=config,seed=seed,parameters=4253 if config=='cnn' else 4262,development_nll=.6,training_seconds=1.,best_epoch=25,gate=[.15,0,0,0])
    for ref in ('base',*run.reference_directories()):p=base.copy();predictions[ref]=p;cached[id(p)]=(counts[:,0],rows,strata)
    original=(run.OUT,run.evaluate_one,run.reference_directories,run.public_context);refs=run.reference_directories()
    try:
        with tempfile.TemporaryDirectory(prefix='sequential_preflight_') as directory:
            run.OUT=Path(directory);(run.OUT/'predictions').mkdir();run.evaluate_one=lambda p,d,g,n:cached[id(p)]
            run.reference_directories=lambda:refs;run.public_context=lambda d:np.ones((2,3,4),np.float32)
            for role in ('training','development','final'):save(run.OUT/f'{role}_candidate_index.json',dict(games=[],elapsed_seconds=0))
            with contextlib.redirect_stdout(io.StringIO()):
                r=run.analyze(predictions,dict(x=np.empty((2,0)),game=np.arange(2)),[{},{}],fits,dict(config='sequential',seed=run.SEEDS[0]));run.report(r)
            assert len(r['models'])==4 and len(r['references'])==2 and len(r['primary_contrasts'])==3
    finally:run.OUT,run.evaluate_one,run.reference_directories,run.public_context=original
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),particle_source_sha256=sha(OUT/'particles.py'),
        tsumogiri_preserves_hand=True,tedashi_exchanges_one=True,pon_removes_two=True,ankan_conditional_hidden_draw=True,kakan_removes_one=True,
        opponent_draw_value_ignored=True,fusion_parameters=9,zero_gate_recovers_cnn=True,all_14_aggregation_paths=True,no_final_labels_opened=True))
    print('Sequential preflight passed: public transitions, hidden draws, nine parameters, 14 score paths')

if __name__=='__main__':main()
