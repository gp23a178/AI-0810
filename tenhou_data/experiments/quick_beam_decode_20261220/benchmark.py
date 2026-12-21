"""Benchmark on known development data; freeze sample size and scoring before final."""
import time,os
from common_new import *
from beam import load_body,make_search,encode,tf
def main():
    assert remaining()>1800
    old=legacy();known=OUT.parent/'quick_local_global100_20261220'
    with np.load(known/'development_public.npz') as d:data={k:d[k][:32] for k in d.files}
    model=load_body()
    sm=tf.saved_model.load(str(OLD/'models/history_joint/saved_model')).signatures['serving_default']
    e=data['events'];length=max(1,int((e[:,:,1]!=0).sum(1).max()))
    sample=dict(x=tf.constant(data['x'],tf.float32),extra=tf.constant(data['extra'],tf.float32),events=tf.constant(e[:,:length],tf.uint8))
    actual=model(sample,training=False)['probabilities'].numpy()
    expected=sm(features=sample['x'],public_state=sample['extra'],events=sample['events'])['count_probabilities'].numpy()
    assert np.allclose(actual,expected,atol=2e-6)
    weights=[v.numpy().copy() for v in model.variables]
    h=encode(model,data['x'],data['extra'],data['events'])
    timings={};searches={}
    for k in (1,4,8):
        search=make_search(model,k);searches[k]=search
        start=time.perf_counter();hands,scores=search(h,tf.constant(data['x'][:,-35:-1],tf.float32),tf.constant(data['extra'][:,:3],tf.float32))
        first=time.perf_counter()-start
        start=time.perf_counter();hands,scores=search(h,tf.constant(data['x'][:,-35:-1],tf.float32),tf.constant(data['extra'][:,:3],tf.float32));seconds=time.perf_counter()-start
        hands=hands.numpy();assert np.array_equal(hands.sum(-1),np.broadcast_to(data['extra'][:,None,:3],hands.shape[:3]))
        assert np.all(hands.sum(2)<=data['x'][:,None,-35:-1])
        timings[str(k)]=dict(first_batch_seconds=first,warm_batch_seconds=seconds,positions=32)
        status('benchmark_width',width=k,seconds=seconds)
    # Greedy consistency under its own predicted prefix.
    greedy,_=searches[1](h,tf.constant(data['x'][:,-35:-1],tf.float32),tf.constant(data['extra'][:,:3],tf.float32))
    outputs=model({**sample,'teacher':tf.cast(greedy[:,0],tf.int32)},training=False)
    assert np.array_equal(tf.argmax(outputs['joint_logits'],-1).numpy(),greedy[:,0].numpy().reshape(-1,102))
    # Exhaustive two-possibility synthetic case: beam4/8 must recover exact max joint probability.
    x=data['x'][:1].copy();extra=data['extra'][:1].copy();x[:,-35:-1]=0;x[0,-35]=1;x[0,-34]=1;extra[:,:3]=[1,0,0]
    hh=encode(model,x,extra,e[:1]);poss=np.zeros((2,3,34),np.int32);poss[0,0,0]=1;poss[1,0,1]=1
    inp=dict(x=tf.constant(np.repeat(x,2,0),tf.float32),extra=tf.constant(np.repeat(extra,2,0),tf.float32),events=tf.constant(np.repeat(e[:1,:length],2,0),tf.uint8),teacher=tf.constant(poss))
    lp=tf.nn.log_softmax(model(inp,training=False)['joint_logits'],-1).numpy()
    true_scores=np.take_along_axis(lp,poss.reshape(2,102,1),-1)[...,0].sum(-1)
    for k in (4,8):
        hand,score=searches[k](hh,tf.constant(x[:,-35:-1],tf.float32),tf.constant(extra[:,:3],tf.float32))
        assert np.isclose(score.numpy()[0,0],true_scores.max(),atol=3e-5)
        assert np.isfinite(score.numpy()[0]).sum()==2
    assert all(np.array_equal(a,b.numpy()) for a,b in zip(weights,model.variables))
    estimate=sum(timings[str(k)]['warm_batch_seconds'] for k in (1,4,8))*50+180
    assert estimate<remaining()-420,'Projected evaluation exceeds report reserve'
    save(OUT/'benchmark.json',dict(timings=timings,estimated_evaluation_seconds=estimate,restored_saved_model_parity=True,greedy_self_prefix_consistency=True,synthetic_exhaustive_match=True,underfull_beams_legal=True,model_variables_unchanged=True))
    paths=[OUT/'beam.py',OUT/'benchmark.py',OUT/'score.py',OUT/'prepare.py',OLD/'models.py']
    save(OUT/'protocol.json',dict(start=START,deadline=DEADLINE,report_reserve_seconds=420,final_games=50,max_positions_per_game=32,widths=[1,4,8],batch=32,no_training=True,primary_contrasts=[['beam1','allocation'],['beam4','allocation'],['beam8','allocation']],uncertainty='10000 paired whole-game bootstrap, simultaneous95 for 3 comparisons',selection='best cumulative joint log probability at step102; no length penalty, no shanten/riichi filter, fixed seat1-3 and tile1-34 order',baseline='maximum expected overlap allocation of calibrated marginal head of same history_joint2000; CNN corrected allocation fixed reference only',scope='beam widths isolate search width; allocation-versus-beam also changes marginal output to existing autoregressive joint output and objective',candidate='K joint three-opponent hand hypotheses, not K per-player combinations; output top one only',sources={str(p.relative_to(ROOT)):sha(p) for p in paths},model_weights_sha256=sha(OLD/'models/history_joint/best.weights.h5'),temperature=read(OLD/'probability_calibration.json')['history_joint']['count_temperature'],reference_cnn_seed=2026121302))
    save(OUT/'models_frozen.json',dict(timestamp=time.time(),weights_sha256=sha(OLD/'models/history_joint/best.weights.h5'),protocol_sha256=sha(OUT/'protocol.json'),score_sha256=sha(OUT/'score.py')))
    status('frozen_before_final',projected_seconds=estimate)
if __name__=='__main__':main()
