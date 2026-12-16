"""Test suit boundaries, matched initialization, rank communication and score paths."""
from pathlib import Path
import importlib.util,tempfile,contextlib,io
import numpy as np
OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cnn_preflight',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import save,sha,require_baseline

def main():
    require_baseline()
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    from rank_models import make_model,RankMix,PARAMETERS
    f=dict(t=tf.constant(np.random.default_rng(1).normal(size=(2,3,34,140)).astype(np.float32)),
        prior=tf.zeros((2,3,34,5)),base=tf.fill((2,3,34,5),.2))
    models={}
    for name in run.NAMES:
        model=make_model(name,run.SEEDS[0],run.parent.feature_mask('full_joint'));p=tf.exp(model(f)).numpy()
        assert model.count_params()==PARAMETERS[name] and np.allclose(p,.2,atol=1e-6);models[name]=model
    assert all(np.array_equal(a.numpy(),b.numpy()) for a,b in zip(models['pointwise24'].variables,models['rank_cnn24'].variables))
    # A 9-man signal reaches 8-man but must never reach 1-pin, an honor or another opponent.
    h=np.zeros((1,3,34,24),np.float32);h[0,0,8,0]=1
    cnn=RankMix(True);control=RankMix(False);cnn.kernel.assign(tf.ones_like(cnn.kernel));control.kernel.assign(tf.ones_like(control.kernel))
    a=cnn(tf.constant(h)).numpy();b=control(tf.constant(h)).numpy()
    assert a[0,0,7,0]==1 and b[0,0,7,0]==0 and a[0,0,9,0]==0 and np.all(a[0,1:]==0)
    h.fill(0);h[0,0,27,0]=1;a=cnn(tf.constant(h)).numpy()
    assert a[0,0,27,0]==1 and a[0,0,28,0]==0 and a[0,0,26,0]==0
    h=np.random.default_rng(3).normal(size=(2,3,34,24)).astype(np.float32)
    permutation=np.r_[np.arange(9,18),np.arange(0,9),np.arange(18,34)]
    assert np.allclose(cnn(tf.constant(h[:,:,permutation])).numpy(),cnn(tf.constant(h)).numpy()[:,:,permutation],atol=1e-6)
    predictions={};cached={};fits={}
    for config in run.NAMES:
        for seed in run.SEEDS:
            key=f'{config}_{seed}';p=np.zeros((2,3,34,5),np.float32);p[...,0]=1;predictions[key]=p
            rows=np.array([[12,3,80,102,20,39,0,0],[13,3,81,102,21,39,0,0]],float)
            strata=np.tile(np.array([[[12,3,39,0]],[[13,3,39,0]]],float),(1,len(run.STRATA),1))
            cached[id(p)]=(np.zeros((2,3,34),np.uint8),rows,strata)
            fits[key]=dict(config=config,seed=seed,parameters=PARAMETERS[config],development_nll=.6,training_seconds=1.,best_epoch=25)
    for key in ('base',*run.reference_directories()):
        p=np.zeros((2,3,34,5),np.float32);p[...,0]=1;predictions[key]=p
        cached[id(p)]=(np.zeros((2,3,34),np.uint8),rows,strata)
    original_out,original_eval,original_references=run.OUT,run.evaluate_one,run.reference_directories
    fixed_references=run.reference_directories()
    try:
        with tempfile.TemporaryDirectory(prefix='rank_cnn_preflight_') as temporary:
            run.OUT=Path(temporary);(run.OUT/'predictions').mkdir();run.evaluate_one=lambda p,d,g,n:cached[id(p)]
            run.reference_directories=lambda:fixed_references
            with contextlib.redirect_stdout(io.StringIO()):
                r=run.analyze(predictions,dict(x=np.empty((2,0)),game=np.arange(2)),[{},{}],fits,dict(config='rank_cnn24',seed=run.SEEDS[0]));run.report(r)
            assert len(r['models'])==3 and len(r['references'])==5 and len(r['primary_contrasts'])==3
            assert all(m['value']==0 for m in r['primary_contrasts'].values()) and (run.OUT/'比較結果.txt').exists()
    finally:run.OUT=original_out;run.evaluate_one=original_eval;run.reference_directories=original_references
    save(OUT/'preflight.json',dict(passed=True,source_sha256=sha(OUT/'run.py'),architecture_sha256=sha(OUT/'rank_models.py'),
        parameter_counts=PARAMETERS,matched_initial_weights=True,initial_probabilities_equal_backbone=True,suit_boundaries_valid=True,
        honors_do_not_mix=True,opponent_seats_do_not_mix=True,suit_permutation_equivariant=True,neighbor_path_changes_output=True,
        all_14_score_paths=True,all_3_contrasts=True,no_final_labels_opened=True,tensorflow=tf.__version__))
    print('CNN preflight passed: parameters, initialization, neighbors, suits/honors/seats, 14 score paths')

if __name__=='__main__':main()
