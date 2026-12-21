"""Same hand loss, static feasible rank pairs, two small added coefficients."""
import os,time,hashlib,math
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
relations=load_module('swap_relations',OUT.parent/'quick_local_global100_20261220/relations.py')
WEIGHTS={'control':0.,'weak':.02,'medium':.05}
TAU=.1
def ranking_loss(lp,indices,signs,mask):
    p=tf.exp(lp);tails=tf.reverse(tf.cumsum(tf.reverse(p[...,1:],[-1]),-1),[-1])
    values=tf.gather(tf.reshape(tails,[-1,408]),indices,axis=1,batch_dims=1)
    delta=tf.reduce_sum(values*tf.cast(signs,tf.float32),-1)
    losses=tf.nn.softplus(-delta/TAU)
    per_position=tf.reduce_sum(losses*mask,axis=1)/tf.maximum(tf.reduce_sum(mask,axis=1),1.)
    return tf.reduce_mean(per_position)
def fit(config,seed,train,dev,ty,dy,pairs,active):
    model=relations.make_model('local',seed,active);sample={k:tf.constant(v[:8]) for k,v in train.items()}
    assert np.allclose(tf.exp(model(sample)).numpy(),train['base'][:8],atol=2e-6)
    assert model.count_params()==4301
    initial=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
    opt=tf.keras.optimizers.AdamW(.0005,weight_decay=.0001);opt.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y,ix,sign,mask):
        with tf.GradientTape() as tape:
            lp=model(f);ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
            rank=ranking_loss(lp,ix,sign,mask)
            loss=ce+.05*kl+WEIGHTS[config]*rank
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        opt.apply_gradients(zip(grads,model.trainable_variables));return tf.stack([loss,ce,kl,rank])
    start=time.monotonic();history=[]
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(ty));losses=[]
        for j in range(0,len(order),128):
            ix=order[j:j+128]
            losses.append(step({k:tf.constant(v[ix]) for k,v in train.items()},tf.constant(ty[ix]),tf.constant(pairs['indices'][ix]),tf.constant(pairs['signs'][ix]),tf.constant(pairs['mask'][ix])).numpy())
        losses=np.asarray(losses);assert np.isfinite(losses).all()
        history.append(dict(epoch=epoch+1,total_loss=float(losses[:,0].mean()),hand_ce=float(losses[:,1].mean()),kl=float(losses[:,2].mean()),rank_loss=float(losses[:,3].mean())))
        if (epoch+1)%5==0:status('training',config=config,seed=seed,epoch=epoch+1,seconds=time.monotonic()-start)
        assert remaining()>550
    p=np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in dev.items()})).numpy() for i in range(0,len(dy),256)])
    nll=float(-np.log(np.maximum(np.take_along_axis(p,dy[...,None],-1)[...,0],1e-10)).mean());assert math.isfinite(nll)
    directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
    model.save_weights(directory/'final.weights.h5');fsync(directory/'final.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for q in directory.rglob('*'):
        if q.is_file():fsync(q)
    exported=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default'](public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
    assert np.allclose(exported,tf.exp(model(sample)).numpy(),atol=1e-6)
    info=dict(config=config,seed=seed,parameters=4301,initial_weights_sha256=initial,epochs=25,development_nll=nll,training_seconds=time.monotonic()-start,history=history,rank_coefficient=WEIGHTS[config],hand_loss_weight=1.,export_parity=True,weights_sha256=sha(directory/'final.weights.h5'))
    save(directory/'complete.json',info);status('trained',config=config,seed=seed,seconds=info['training_seconds'],development_nll=nll)
    return info
def main():
    assert not (OUT/'final_prepared.json').exists() and remaining()>1800
    old=legacy();active=old.parent.feature_mask('full_joint');train=load_features('train');dev=load_features('development')
    ty=load_public_role('train')['y'];dy=load_public_role('development')['y']
    with np.load(OUT/'train_pairs.npz') as z:pairs={k:z[k] for k in ('indices','signs','mask')}
    assert len(ty)==len(dy)==3200
    # Empty teacher masks must contribute exactly zero rank loss.
    lp=tf.math.log(tf.constant(train['base'][:8])+1e-30)
    assert float(ranking_loss(lp,tf.constant(pairs['indices'][:8]),tf.constant(pairs['signs'][:8]),tf.zeros_like(tf.constant(pairs['mask'][:8]))).numpy())==0.
    toy=tf.Variable(tf.zeros([1,3,34,5]))
    with tf.GradientTape() as tape:
        toy_loss=ranking_loss(tf.nn.log_softmax(toy,-1),tf.constant([[[0,4,0,0]]]),tf.constant([[[1,-1,0,0]]]),tf.ones([1,1]))
    g=tape.gradient(toy_loss,toy).numpy()
    assert g[0,0,0,1]<0 and g[0,0,1,1]>0
    save(OUT/'gradient_checks.json',dict(empty_pairs_zero_loss=True,gradient_rewards_better_candidate=True))
    save(OUT/'protocol.json',dict(configs=NAMES,rank_coefficients=WEIGHTS,tau=TAU,hand_loss_weight=1,kl_weight=.05,seeds=SEEDS,epochs=25,batch=128,learning_rate=.0005,weight_decay=.0001,gradient_clip=1,features=140,width=24,parameters=4301,frozen_body_games=2000,additional_training_games=100,development_games=100,final_games=50,max_positions_per_game=32,teacher_pairs='fixed source CNN trained on same100; feasible single-seat replacement or two-seat exchange; only teacher match gain>0; max16 uniformly sampled pairs per position; per-position average; no data oversampling',primary_contrasts=[['weak','control'],['medium','control']],primary_ci='10000 paired whole-game bootstrap Bonferroni simultaneous95 family2 conditional on3 seeds',selection='fixed epoch25; mean development hand NLL then seed NLL before final',display='unchanged maximum expected overlap allocation, exact public concealed sizes and0..4/shared supply constraints',sources={str(q.relative_to(ROOT)):sha(q) for q in [Path(__file__),OUT/'pairs.py',OUT/'prepare_pairs.py',OUT/'prepare.py',OUT/'common_new.py',OUT.parent/'quick_local_global100_20261220/relations.py']},data_hashes={r:{t:sha(OUT/f'{r}_{t}.npz') for t in ('features','public')} for r in ('train','development')},pairs_sha256=sha(OUT/'train_pairs.npz')))
    fits={}
    for seed in SEEDS:
        initial=[]
        for config in NAMES:
            tf.keras.backend.clear_session();info=fit(config,seed,train,dev,ty,dy,pairs,active);fits[f'{config}_{seed}']=info;initial.append(info['initial_weights_sha256'])
        assert len(set(initial))==1
    config=min(NAMES,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]));seed=min(SEEDS,key=lambda s:fits[f'{config}_{s}']['development_nll'])
    save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,selected=dict(config=config,seed=seed),protocol_sha256=sha(OUT/'protocol.json'),export_hashes={str(q.relative_to(OUT)):sha(q) for q in (OUT/'models').rglob('*') if q.is_file()}))
    status('models_frozen',config=config,seed=seed)
if __name__=='__main__':main()
