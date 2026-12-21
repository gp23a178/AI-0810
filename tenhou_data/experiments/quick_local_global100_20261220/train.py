"""Fixed 25-epoch matched four-way comparison, three seeds."""
import hashlib,os,time,math
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
from relations import make_model,test_relations,CONFIGS
def fit(config,seed,train,dev,ty,dy,active):
    model=make_model(config,seed,active)
    sample={k:tf.constant(v[:8]) for k,v in train.items()}
    assert np.allclose(tf.exp(model(sample)).numpy(),train['base'][:8],atol=2e-6)
    assert model.count_params()==4301
    ih=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
    opt=tf.keras.optimizers.AdamW(.0005,weight_decay=.0001);opt.build(model.trainable_variables)
    @tf.function(reduce_retracing=True)
    def step(f,y):
        with tf.GradientTape() as tape:
            lp=model(f)
            ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
            loss=ce+.05*kl
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        opt.apply_gradients(zip(grads,model.trainable_variables));return loss
    start=time.monotonic();history=[]
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(ty));losses=[]
        for i in range(0,len(order),128):
            ix=order[i:i+128]
            losses.append(float(step({k:tf.constant(v[ix]) for k,v in train.items()},tf.constant(ty[ix])).numpy()))
        assert np.isfinite(losses).all()
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses))))
        if (epoch+1)%5==0:status('training',config=config,seed=seed,epoch=epoch+1,seconds=time.monotonic()-start)
        assert remaining()>550,'Reserve final evaluation/report time'
    p=np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in dev.items()})).numpy() for i in range(0,len(dy),256)])
    nll=float(-np.log(np.maximum(np.take_along_axis(p,dy[...,None],-1)[...,0],1e-10)).mean())
    assert math.isfinite(nll)
    directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
    model.save_weights(directory/'final.weights.h5');fsync(directory/'final.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):return {'count_probabilities':tf.exp(model(dict(t=t,prior=prior,base=base)))}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for path in directory.rglob('*'):
        if path.is_file():fsync(path)
    exported=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default'](public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])['count_probabilities'].numpy()
    assert np.allclose(exported,tf.exp(model(sample)).numpy(),atol=1e-6)
    assert np.all(exported[train['prior'][:8]<=-1e8]==0)
    info=dict(config=config,seed=seed,parameters=model.count_params(),initial_weights_sha256=ih,epochs=25,development_nll=nll,training_seconds=time.monotonic()-start,history=history,weights_sha256=sha(directory/'final.weights.h5'),export_parity=True,physical_probability_mask=True)
    save(directory/'complete.json',info);status('trained',config=config,seed=seed,seconds=info['training_seconds'],development_nll=nll)
    return info
def main():
    assert not (OUT/'final_prepared.json').exists()
    assert remaining()>1800
    save(OUT/'relation_checks.json',test_relations())
    old=legacy();active=old.parent.feature_mask('full_joint')
    train=load_features('train');dev=load_features('development')
    ty=load_public_role('train')['y'];dy=load_public_role('development')['y']
    assert len(ty)==len(dy)==3200
    save(OUT/'protocol.json',dict(configs=NAMES,seeds=SEEDS,epochs=25,batch=128,learning_rate=.0005,weight_decay=.0001,loss='count cross entropy + .05 KL to frozen base',gradient_clip=1,features=140,width=24,parameters=4301,frozen_body_games=2000,additional_training_games=100,development_games=100,final_games=50,max_positions_per_game=32,primary_contrasts=[['both','local'],['both','none']],primary_ci='whole-game bootstrap Bonferroni simultaneous95 for two contrasts conditional on three seeds',selection='fixed epoch25; config mean development NLL then seed NLL before final',display='joint constrained maximum expected overlap; exact public concealed count 0..4 shared supply',scope='extra residual connections; frozen history already contains global information',sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),OUT/'relations.py',OUT/'prepare.py',OUT/'common_new.py']},data_hashes={r:{t:sha(OUT/f'{r}_{t}.npz') for t in ('features','public')} for r in ('train','development')}))
    fits={}
    for seed in SEEDS:
        hashes=[]
        for config in CONFIGS:
            tf.keras.backend.clear_session()
            info=fit(config,seed,train,dev,ty,dy,active);fits[f'{config}_{seed}']=info;hashes.append(info['initial_weights_sha256'])
        assert len(set(hashes))==1
    chosen=min(CONFIGS,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
    selected_seed=min(SEEDS,key=lambda s:fits[f'{chosen}_{s}']['development_nll'])
    save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,selected=dict(config=chosen,seed=selected_seed),protocol_sha256=sha(OUT/'protocol.json'),export_hashes={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*') if p.is_file()}))
    status('models_frozen',config=chosen,seed=selected_seed)
if __name__=='__main__':main()
