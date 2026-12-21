"""Fixed hand loss weight; factorial auxiliary-only ablation."""
import hashlib,os,time,math
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['TF_ENABLE_ONEDNN_OPTS']='0'
from common_new import *
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
from aux_models import make_model,CONFIGS,PARAMETERS
from shape_labels import CLASSES
AUX_WEIGHT=.1
def fit(config,seed,train,dev,ty,dy,targets,active):
    model=make_model(seed,active)
    sample={k:tf.constant(v[:8]) for k,v in train.items()}
    assert np.allclose(tf.exp(model(sample)[0]).numpy(),train['base'][:8],atol=2e-6)
    assert model.count_params()==PARAMETERS
    ih=hashlib.sha256(b''.join(v.numpy().tobytes() for v in model.variables)).hexdigest()
    opt=tf.keras.optimizers.AdamW(.0005,weight_decay=.0001);opt.build(model.trainable_variables)
    progress=float(config in ('progress','both'));shape=float(config in ('shape','both'))
    @tf.function(reduce_retracing=True)
    def step(f,y,target):
        with tf.GradientTape() as tape:
            outputs=model(f);lp=outputs[0]
            ce=-tf.reduce_mean(tf.reduce_sum(tf.one_hot(tf.cast(y,tf.int32),5)*lp,-1))
            kl=tf.reduce_mean(tf.reduce_sum(f['base']*(tf.math.log(tf.maximum(f['base'],1e-30))-lp),-1))
            losses=[-tf.reduce_mean(tf.reduce_sum(tf.one_hot(target[:,:,i],c)*outputs[i+1],-1))/tf.math.log(float(c)) for i,c in enumerate(CLASSES)]
            shape_loss=tf.add_n(losses[1:])/3.
            loss=ce+.05*kl+AUX_WEIGHT*(progress*losses[0]+shape*shape_loss)
        grads=tape.gradient(loss,model.trainable_variables);grads,_=tf.clip_by_global_norm(grads,1.)
        opt.apply_gradients(zip(grads,model.trainable_variables));return tf.stack([loss,ce,losses[0],shape_loss])
    start=time.monotonic();history=[]
    for epoch in range(25):
        order=np.random.default_rng(seed+epoch).permutation(len(ty));losses=[]
        for i in range(0,len(order),128):
            ix=order[i:i+128]
            losses.append(step({k:tf.constant(v[ix]) for k,v in train.items()},tf.constant(ty[ix]),tf.constant(targets[ix])).numpy())
        losses=np.asarray(losses);assert np.isfinite(losses).all()
        history.append(dict(epoch=epoch+1,total_loss=float(losses[:,0].mean()),hand_ce=float(losses[:,1].mean()),progress_loss_normalized=float(losses[:,2].mean()),shape_loss_normalized=float(losses[:,3].mean())))
        if (epoch+1)%5==0:status('training',config=config,seed=seed,epoch=epoch+1,seconds=time.monotonic()-start)
        assert remaining()>550,'Reserve final evaluation/report time'
    p=np.concatenate([tf.exp(model({k:tf.constant(v[i:i+256]) for k,v in dev.items()})[0]).numpy() for i in range(0,len(dy),256)])
    nll=float(-np.log(np.maximum(np.take_along_axis(p,dy[...,None],-1)[...,0],1e-10)).mean());assert math.isfinite(nll)
    directory=OUT/'models'/config/str(seed);directory.mkdir(parents=True,exist_ok=True)
    model.save_weights(directory/'final.weights.h5');fsync(directory/'final.weights.h5')
    module=tf.Module();module.export_variables=[v.value for v in model.variables]
    @tf.function(input_signature=[tf.TensorSpec([None,3,34,140],tf.float32,name='public_features'),tf.TensorSpec([None,3,34,5],tf.float32,name='public_log_prior'),tf.TensorSpec([None,3,34,5],tf.float32,name='frozen_probabilities')])
    def infer(t,prior,base):
        outputs=model(dict(t=t,prior=prior,base=base))
        return {name:tf.exp(o) for name,o in zip(('count_probabilities','current_shanten_probabilities','pair_kind_probabilities','triplet_kind_probabilities','quad_kind_probabilities'),outputs)}
    tf.saved_model.save(module,str(directory/'saved_model'),signatures={'serving_default':infer.get_concrete_function()})
    for path in directory.rglob('*'):
        if path.is_file():fsync(path)
    exported=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default'](public_features=sample['t'],public_log_prior=sample['prior'],frozen_probabilities=sample['base'])
    for key,o in zip(('count_probabilities','current_shanten_probabilities','pair_kind_probabilities','triplet_kind_probabilities','quad_kind_probabilities'),model(sample)):
        assert np.allclose(exported[key].numpy(),tf.exp(o).numpy(),atol=1e-6)
    assert np.all(exported['count_probabilities'].numpy()[train['prior'][:8]<=-1e8]==0)
    info=dict(config=config,seed=seed,parameters=model.count_params(),initial_weights_sha256=ih,epochs=25,development_nll=nll,training_seconds=time.monotonic()-start,history=history,weights_sha256=sha(directory/'final.weights.h5'),export_parity=True,physical_probability_mask=True,hand_loss_weight=1,progress_loss_weight=AUX_WEIGHT*progress,shape_loss_weight=AUX_WEIGHT*shape)
    save(directory/'complete.json',info);status('trained',config=config,seed=seed,seconds=info['training_seconds'],development_nll=nll)
    return info
def main():
    assert not (OUT/'final_prepared.json').exists()
    assert remaining()>1800
    old=legacy();active=old.parent.feature_mask('full_joint')
    train=load_features('train');dev=load_features('development')
    ty=load_public_role('train')['y'];dy=load_public_role('development')['y']
    targets=np.load(OUT/'train_teachers.npz')['targets']
    assert len(ty)==len(dy)==3200
    save(OUT/'protocol.json',dict(configs=NAMES,seeds=SEEDS,epochs=25,batch=128,learning_rate=.0005,weight_decay=.0001,hand_loss_weight=1,kl_weight=.05,aux_weight=AUX_WEIGHT,aux_normalization='CE divided by log(class_count), shape average across 3 tasks',aux_targets=list(CLASSES),progress_target='current shanten min6, not future turn',shape_targets=['number of concealed kinds >=2','number of concealed kinds >=3','number of concealed kinds ==4'],features=140,width=24,parameters=PARAMETERS,frozen_body_games=2000,additional_training_games=100,development_games=100,final_games=50,max_positions_per_game=32,primary_contrasts=[['progress','hand'],['shape','hand'],['both','hand']],primary_ci='whole-game bootstrap Bonferroni simultaneous95 for three contrasts conditional on 3 seeds',selection='fixed epoch25; config mean development hand NLL then seed NLL before final',display='same joint maximum expected overlap allocation, no auxiliary filtering, exact concealed count 0..4 shared supply',architecture='same near-only CNN with all auxiliary heads present in every config; only auxiliary loss switches change',sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),OUT/'aux_models.py',OUT/'shape_labels.py',OUT/'prepare_labels.py',OUT/'prepare.py',OUT/'common_new.py',OUT.parent/'quick_local_global100_20261220/relations.py']},data_hashes={r:{t:sha(OUT/f'{r}_{t}.npz') for t in ('features','public','teachers')} for r in ('train','development')}))
    fits={}
    for seed in SEEDS:
        hashes=[]
        for config in CONFIGS:
            tf.keras.backend.clear_session()
            info=fit(config,seed,train,dev,ty,dy,targets,active);fits[f'{config}_{seed}']=info;hashes.append(info['initial_weights_sha256'])
        assert len(set(hashes))==1
    chosen=min(CONFIGS,key=lambda c:np.mean([fits[f'{c}_{s}']['development_nll'] for s in SEEDS]))
    selected_seed=min(SEEDS,key=lambda s:fits[f'{chosen}_{s}']['development_nll'])
    save(OUT/'models_frozen.json',dict(timestamp=time.time(),fits=fits,selected=dict(config=chosen,seed=selected_seed),protocol_sha256=sha(OUT/'protocol.json'),export_hashes={str(p.relative_to(OUT)):sha(p) for p in (OUT/'models').rglob('*') if p.is_file()}))
    status('models_frozen',config=chosen,seed=selected_seed)
if __name__=='__main__':main()
