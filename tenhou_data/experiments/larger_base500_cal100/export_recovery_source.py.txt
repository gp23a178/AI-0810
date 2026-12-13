"""Bounded-storage categorical base500 and independent contextual calibration100."""
import argparse, gc, hashlib, json, os, sys, tempfile, time
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
from prepare import ROOT,OUT,OLD,NAME,RAW_NAME,BASE_NAME,REFERENCE,atomic_json,model_hashes
import numpy as np
import tensorflow as tf
from pifw_count_distribution import build_distribution_model
from pifw_probability_calibration import FiveClassCalibration,weights_digest,frozen_base
from pifw_context_calibration import PublicContextSignals,signal_names
from pifw_tehai_yosoku import feature_names,SCHEMA,model_path
from pifw_moderu_seisei import examples
from pifw_maintenance_records import require_free_space,completed_model
from pifw_dataset_cache import preprocessing_hash
from pifw_research_audit import sha

def sync_files(directory):
    for p in Path(directory).rglob('*'):
        if p.is_file():
            with p.open('rb') as f:os.fsync(f.fileno())
    fd=os.open(directory,os.O_RDONLY);os.fsync(fd);os.close(fd)

def arrays(role):
    games=json.loads((OUT/'datasets.json').read_text())[role]
    directory=OUT/'arrays'/role;directory.mkdir(parents=True,exist_ok=True)
    rows=sum(g['training_rows']*4 for g in games)
    config=dict(ids=[g['game_id'] for g in games],rows=rows,preprocessing_hash=preprocessing_hash(),
        files={str(ROOT/g[k]):sha(ROOT/g[k]) for g in games for k in ['csv_path','meta_path']})
    marker=directory/'complete.json'
    if marker.exists():
        assert json.loads(marker.read_text())==config
        return np.load(directory/'x.npy',mmap_mode='r'),np.load(directory/'y.npy',mmap_mode='r'),config
    progress=directory/'progress.json'
    start=json.loads(progress.read_text()) if progress.exists() else dict(config=config,games=0,rows=0)
    assert start['config']==config
    if not start['games']:
        require_free_space(directory,rows*3*(390+34)+1024**2)
        x=np.lib.format.open_memmap(directory/'x.npy',mode='w+',dtype=np.uint8,shape=(rows,3,390))
        y=np.lib.format.open_memmap(directory/'y.npy',mode='w+',dtype=np.uint8,shape=(rows,3,34))
    else:
        x=np.load(directory/'x.npy',mmap_mode='r+');y=np.load(directory/'y.npy',mmap_mode='r+')
    pos=start['rows']
    for i in range(start['games'],len(games)):
        g=games[i];item=(ROOT/g['csv_path'],ROOT/g['meta_path'],g)
        samples=list(examples([item],'counts',SCHEMA));xs,ys,_=zip(*samples)
        n=len(xs);assert n==g['training_rows']*4
        x[pos:pos+n]=np.asarray(xs,dtype=np.uint8);y[pos:pos+n]=np.asarray(ys,dtype=np.uint8)
        pos+=n;del samples,xs,ys
        if (i+1)%10==0 or i+1==len(games):
            x.flush();y.flush();sync_files(directory)
            atomic_json(progress,dict(config=config,games=i+1,rows=pos))
            print('Feature arrays',role,i+1,'/',len(games),flush=True)
    assert pos==rows
    atomic_json(marker,config)
    return x,y,config

def data(x,y):
    # Same observer-case permutation followed by buffer shuffle as the original base200.
    order=np.random.default_rng(42).permutation(len(x))
    def chunks():
        for start in range(0,len(order),2048):
            ix=order[start:start+2048]
            yield np.asarray(x[ix]).reshape(-1,390),np.asarray(y[ix]).reshape(-1,34)
    d=tf.data.Dataset.from_generator(chunks,output_signature=(tf.TensorSpec((None,390),tf.uint8),tf.TensorSpec((None,34),tf.uint8))).unbatch()
    d=d.apply(tf.data.experimental.assert_cardinality(len(x)*3))
    options=tf.data.Options();options.threading.private_threadpool_size=1
    return d.shuffle(min(len(x)*3,32768),seed=42).batch(128).prefetch(1).with_options(options)

def normalization(x):
    total=np.zeros(390,np.float64);squares=total.copy();n=0
    for start in range(0,len(x),2048):
        a=np.asarray(x[start:start+2048],dtype=np.float64).reshape(-1,390)
        total+=a.sum(0);squares+=(a*a).sum(0);n+=len(a)
    mean=total/n;var=np.maximum(squares/n-mean*mean,0)
    atomic_json(OUT/'normalization.json',dict(mean=mean.tolist(),variance=var.tolist(),rows=n,source='base500 training only'))
    return mean,var

def compile_model(model):
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='count_accuracy')],steps_per_execution=32)

def export(model,target,manifest,history,sample):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():assert completed_model(target);return
    module=tf.Module();module.model=model
    @tf.function(input_signature=[tf.TensorSpec((None,390),tf.float32,name='features')])
    def serve(features):
        p=module.model(features,training=False)
        return dict(count_probabilities=p,expected_counts=tf.reduce_sum(p*tf.range(5,dtype=tf.float32),-1))
    with tempfile.TemporaryDirectory(prefix='.larger-export-',dir=target.parent) as tmp:
        staging=Path(tmp)/target.name;staging.mkdir()
        model.save(staging/'tehai_yosoku.keras')
        tf.saved_model.save(module,str(staging/'saved_model'),signatures={'serving_default':serve})
        reload=tf.keras.models.load_model(staging/'tehai_yosoku.keras',compile=False)
        serving=tf.saved_model.load(str(staging/'saved_model')).signatures['serving_default']
        p=model(sample,training=False).numpy()
        np.testing.assert_allclose(reload(sample).numpy(),p,atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(serving(features=sample)['count_probabilities'].numpy(),p,atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        atomic_json(staging/'model.json',manifest);atomic_json(staging/'history.json',history)
        sync_files(staging);staging.replace(target)
    sync_files(target.parent)
    print('Exported',target.name,flush=True)

def train(stage):
    selection=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selection['frozen_reference_hashes']
    datasets=json.loads((OUT/'datasets.json').read_text())
    role='base' if stage=='base' else 'calibration'
    target=ROOT/'tenhou_data/models'/('500_games' if stage=='base' else '600_games')/(RAW_NAME if stage=='base' else NAME)
    if completed_model(target):print('Completed model exists',target,flush=True);return
    x,y,stamp=arrays(role);steps=(len(x)*3+127)//128
    cp=OUT/(stage+'_checkpoints');cp.mkdir(exist_ok=True);state_path=cp/'state.json'
    config=dict(stage=stage,selection_hash=sha(OUT/'selection.json'),dataset_hash=hashlib.sha256(json.dumps(stamp,sort_keys=True).encode()).hexdigest(),
        epochs=12,batch_size=128,seed=42,learning_rate=.001,steps=steps,steps_per_execution=32,
        shape=list(x.shape),tensorflow=tf.__version__,keras=tf.keras.__version__,training_code_sha256=sha(Path(__file__)))
    history={};initial=0;resumes=[];head=None
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['config']!=config:
            # A recorded export-only fix may reuse a fully completed checkpoint, never continue fitting under changed code.
            recovery=json.loads((OUT/'export_recovery.json').read_text())
            assert stage=='calibration' and state['completed_epochs']==12
            assert state['config']['training_code_sha256']==recovery['training_source_sha256']
            assert config['training_code_sha256']==recovery['export_source_sha256']
            assert {k:v for k,v in state['config'].items() if k!='training_code_sha256'}=={k:v for k,v in config.items() if k!='training_code_sha256'}
            config=state['config']
        model=tf.keras.models.load_model(cp/state['model_file'])
        history=state['history'];initial=state['completed_epochs'];resumes=state.get('resumes',[])+[initial]
        assert int(model.optimizer.iterations.numpy())==initial*steps
        print('Resuming',stage,'completed epoch',initial,flush=True)
    elif stage=='base':
        mean,var=normalization(x);model=build_distribution_model(mean,var,64,.001);compile_model(model)
    else:
        base=tf.keras.models.load_model(model_path(RAW_NAME)/'tehai_yosoku.keras',compile=False);base.trainable=False
        inputs=tf.keras.Input((390,),name='features')
        p=base(inputs,training=False);signals=PublicContextSignals(feature_names('counts'),name='public_context_signals')(inputs)
        p=FiveClassCalibration(1e-5,name='context_calibration')([p,signals])
        model=tf.keras.Model(inputs,p,name='larger_data_context_calibration');compile_model(model)
    frozen_hash=None
    if stage=='calibration':
        base=frozen_base(model);frozen_hash=weights_digest(base)
        assert sum(int(np.prod(v.shape)) for v in model.trainable_variables)==196
        # Cache only probabilities; signals are recomputed from compact uint8 rows, not stored as multi-GB arrays.
        path=OUT/'arrays/calibration/frozen_probabilities.npy';marker=path.with_suffix('.json')
        fixed=dict(base_weights=frozen_hash,rows=len(x)*3,base_keras_sha256=sha(model_path(RAW_NAME)/'tehai_yosoku.keras'))
        if marker.exists():assert json.loads(marker.read_text())==fixed
        else:
            require_free_space(path.parent,len(x)*3*34*5*4+1024**2)
            pmap=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(x)*3,34,5))
            flat=x.reshape(-1,390)
            for start in range(0,len(flat),4096):pmap[start:start+4096]=base(np.asarray(flat[start:start+4096],dtype=np.float32),training=False).numpy()
            pmap.flush();sync_files(path.parent);atomic_json(marker,fixed);del pmap
        pmap=np.load(path,mmap_mode='r')
        pin=tf.keras.Input((34,5));xin=tf.keras.Input((390,))
        pout=model.get_layer('context_calibration')([pin,model.get_layer('public_context_signals')(xin)])
        head=tf.keras.Model([pin,xin],pout)
        head.compile(optimizer=model.optimizer,loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='count_accuracy')],steps_per_execution=32)
        order=np.random.default_rng(42).permutation(len(x))
        def chunks():
            pm=pmap.reshape(len(x),3,34,5)
            for start in range(0,len(order),2048):
                ix=order[start:start+2048]
                yield (np.asarray(pm[ix]).reshape(-1,34,5),np.asarray(x[ix]).reshape(-1,390)),np.asarray(y[ix]).reshape(-1,34)
        d=tf.data.Dataset.from_generator(chunks,output_signature=((tf.TensorSpec((None,34,5),tf.float32),tf.TensorSpec((None,390),tf.uint8)),tf.TensorSpec((None,34),tf.uint8))).unbatch()
        options=tf.data.Options();options.threading.private_threadpool_size=1
        d=d.apply(tf.data.experimental.assert_cardinality(len(x)*3)).shuffle(min(len(x)*3,32768),seed=42).batch(128).prefetch(1).with_options(options)
    else:d=data(x,y)
    class Checkpoint(tf.keras.callbacks.Callback):
        def on_epoch_begin(self,epoch,logs=None):self.started=time.monotonic()
        def on_epoch_end(self,epoch,logs=None):
            for k,v in logs.items():history.setdefault(k,[]).append(float(v))
            assert int(model.optimizer.iterations.numpy())==(epoch+1)*steps
            if frozen_hash:assert weights_digest(frozen_base(model))==frozen_hash
            name=f'epoch{epoch+1}.keras';tmp=cp/('epoch'+str(epoch+1)+'.partial.keras')
            model.save(tmp);sync_files(cp);tmp.replace(cp/name)
            atomic_json(state_path,dict(config=config,completed_epochs=epoch+1,model_file=name,history=history,
                optimizer_steps=int(model.optimizer.iterations.numpy()),resumes=resumes,epoch_seconds=time.monotonic()-self.started))
            print('Durable epoch',stage,epoch+1,'seconds',round(time.monotonic()-self.started,1),flush=True)
    print('Training',stage,'games',len(datasets[role]),'rows',len(x)*3,'steps/epoch',steps,flush=True)
    if initial<12:
        (head or model).fit(d,epochs=12,initial_epoch=initial,verbose=2,callbacks=[Checkpoint()])
    assert all(len(v)==12 for v in history.values())
    manifest=json.loads((model_path(BASE_NAME)/'model.json').read_text())
    for k in ['discard_pattern','expanded_from_model','achievement_day_train_game_ids','high_dan_train_games','reference_training_resume_epochs']:
        manifest.pop(k,None)
    base_ids=[g['game_id'] for g in datasets['base']];cal_ids=[g['game_id'] for g in datasets['calibration']]
    manifest.update(model_name=RAW_NAME if stage=='base' else NAME,
        model_display_name='独立500対局・0〜4枚分布' if stage=='base' else '独立500対局＋局面条件付き補正100・一致枚数最大化',
        train_game_ids=sorted(base_ids if stage=='base' else base_ids+cal_ids),test_game_ids=sorted(g['game_id'] for g in datasets['final']),
        train_positions=sum(g['training_rows'] for g in datasets['base'])+(sum(g['training_rows'] for g in datasets['calibration']) if stage!='base' else 0),
        test_positions=sum(g['training_rows'] for g in datasets['final']),history_stage='base_training' if stage=='base' else 'independent_calibration_only',
        model_type='categorical_count_0to4',loss='sparse_categorical_crossentropy',
        allocation_strategy='max_expected_overlap',probability_stage='raw' if stage=='base' else 'after_context_calibration',
        probability_values=[0,1,2,3,4],output_meaning='P(0)..P(4); expected counts and allocation use the same distribution',
        training_resume_epochs=resumes,tensorflow=tf.__version__,keras=tf.keras.__version__,training_config=config,
        reference_model=BASE_NAME if stage=='base' else REFERENCE,
        extra_games_per_player_limit=12,extra_game_policy=selection['data_policy'])
    manifest['train_target_rows']=manifest['train_positions']*12;manifest['test_target_rows']=manifest['test_positions']*12
    if stage=='calibration':manifest.update(base_train_game_ids=sorted(base_ids),calibration_train_game_ids=sorted(cal_ids),
        base_train_positions=sum(g['training_rows'] for g in datasets['base']),calibration_positions=sum(g['training_rows'] for g in datasets['calibration']),
        calibration_epochs=12,calibration_trainable_parameters=196,calibration_signal_names=signal_names(),
        calibration_independent_of_base_training=True,retrained_base_network=True,
        parent_model=RAW_NAME,probability_parent_model=RAW_NAME,frozen_base_weights_sha256=frozen_hash)
    sample=np.asarray(x[:43]).reshape(-1,390).astype(np.float32)
    if head:
        np.testing.assert_allclose(head([base(sample,training=False),tf.convert_to_tensor(sample)],training=False).numpy(),model(sample,training=False).numpy(),atol=1e-6,rtol=1e-5)
    export(model,target,manifest,history,sample)
    atomic_json(OUT/(stage+'_completed.json'),dict(model=str(target.relative_to(ROOT)),epochs=12,optimizer_steps=12*steps,
        model_sha256=sha(target/'tehai_yosoku.keras'),tensorflow=tf.__version__,keras=tf.keras.__version__))
    assert model_hashes()==selection['frozen_reference_hashes']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['base','calibration']);args=parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42);train(args.stage)

if __name__=='__main__':main()
