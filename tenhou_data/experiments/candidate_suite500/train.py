"""One shared data stream, seven disjoint networks, fixed batches/epochs and checkpoints."""
import argparse,gc,json,mmap,os,time
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
import numpy as np
import tensorflow as tf
from pathlib import Path
from features import ROOT,OUT,WIDTH,cache,save,sync,sha
from prepare import CANDIDATES,model_hashes
from models import build_joint,base_views,build_calibration_joint,calibration_head,augment_batch
from artifacts import export,completed,path
from pifw_probability_calibration import weights_digest
from pifw_maintenance_records import require_free_space
from pifw_dataset_cache import release_pages

def announce(phase):
    status=Path('/proc/self/status').read_text()
    memory={line.split(':')[0]:line.split(':')[1].strip() for line in status.splitlines() if line.startswith(('VmRSS:','VmSize:','VmData:'))}
    save(OUT/'training_phase.json',dict(phase=phase,pid=os.getpid(),memory=memory))

def options():
    o=tf.data.Options();o.threading.private_threadpool_size=1;return o

def base_data(x,y,ordered=False):
    order=np.arange(len(x)) if ordered else np.random.default_rng(42).permutation(len(x))
    def common_chunks():
        for start in range(0,len(order),2048):
            ix=order[start:start+2048]
            if ordered:
                a=np.array(x[start:start+len(ix)]).reshape(-1,WIDTH);b=np.array(y[start:start+len(ix)]).reshape(-1,34)
            else:
                a=np.asarray(x[ix]).reshape(-1,WIDTH);b=np.asarray(y[ix]).reshape(-1,34)
            release_pages(x,y)
            yield a,b
    common=tf.data.Dataset.from_generator(common_chunks,output_signature=(tf.TensorSpec((None,WIDTH),tf.uint8),tf.TensorSpec((None,34),tf.uint8))).unbatch()
    common=common.apply(tf.data.experimental.assert_cardinality(len(x)*3)).shuffle(min(len(x)*3,32768),seed=42).batch(128)
    if ordered:
        rare_x=np.load(OUT/'arrays/base_ordered/rare_x.npy',mmap_mode='r')
        rare_y=np.load(OUT/'arrays/base_ordered/rare_y.npy',mmap_mode='r')
        rare_x._mmap.madvise(mmap.MADV_SEQUENTIAL);rare_y._mmap.madvise(mmap.MADV_SEQUENTIAL)
    else:
        pools=np.load(OUT/'arrays/rare_pools.npz');groups=[pools[f'p{i}'] for i in range(3)]
    def rare_chunks():
        rng=np.random.default_rng(2026120623);xx=x.reshape(-1,WIDTH);yy=y.reshape(-1,34);position=0
        while True:
            if ordered:
                assert position+128<=len(rare_x),'Precomputed rare draw sequence exhausted'
                a=np.array(rare_x[position:position+128]);b=np.array(rare_y[position:position+128]);position+=128
                release_pages(rare_x,rare_y)
            else:
                which=rng.integers(0,3,128);ix=np.empty(128,np.int64)
                for g in range(3):
                    mask=which==g;ix[mask]=rng.choice(groups[g],int(mask.sum()))
                a=np.asarray(xx[ix]);b=np.asarray(yy[ix])
                release_pages(x,y)
            yield a,b
    rare=tf.data.Dataset.from_generator(rare_chunks,output_signature=(tf.TensorSpec((None,WIDTH),tf.uint8),tf.TensorSpec((None,34),tf.uint8))).unbatch().batch(16)
    def pack(index,pair):
        (a,b),(rx,ry)=pair;k=tf.minimum(tf.shape(a)[0],16)
        ar=tf.concat([a[:-k],rx[:k]],0);br=tf.concat([b[:-k],ry[:k]],0)
        aug,by=augment_batch(a,b,index)
        truth={n:(br if n=='rare' else by if n=='suit' else b) for n in CANDIDATES}
        return dict(common=a,rare=ar,suit=aug),truth
    return tf.data.Dataset.zip((common,rare)).enumerate().map(pack,num_parallel_calls=1).apply(
        tf.data.experimental.assert_cardinality((len(x)*3+127)//128)).prefetch(1).with_options(options())

def calibration_data(x,y,p):
    order=np.random.default_rng(42).permutation(len(x))
    def chunks():
        for start in range(0,len(order),2048):
            ix=order[start:start+2048];lo=start*3;hi=(start+len(ix))*3
            a=np.asarray(x[ix]).reshape(-1,WIDTH);b=np.asarray(y[ix]).reshape(-1,34)
            probabilities=np.array(p[lo:hi])
            release_pages(p,x,y)
            yield (probabilities,a),{n:b for n in CANDIDATES}
    sig=((tf.TensorSpec((None,len(CANDIDATES),34,5),tf.float32),tf.TensorSpec((None,WIDTH),tf.uint8)),
         {n:tf.TensorSpec((None,34),tf.uint8) for n in CANDIDATES})
    return tf.data.Dataset.from_generator(chunks,output_signature=sig).unbatch().apply(
        tf.data.experimental.assert_cardinality(len(x)*3)).shuffle(min(len(x)*3,32768),seed=42).batch(128).prefetch(1).with_options(options())

def source_config(stage,rows):
    files=['features.py','models.py','train.py','prepare.py']
    sources={n:sha(OUT/n) for n in files}
    directory=OUT/'sources';directory.mkdir(exist_ok=True)
    for n,h in sources.items():
        p=directory/(h+'_'+n+'.txt')
        if not p.exists():
            with p.open('wb') as f:f.write((OUT/n).read_bytes());f.flush();os.fsync(f.fileno())
    return dict(stage=stage,selection_hash=sha(OUT/'selection.json'),sources=sources,
        dataset_hash=sha(OUT/'arrays'/('base' if stage=='base' else 'calibration')/'complete.json'),
        rows=rows,steps=(rows+127)//128,epochs=12,batch_size=128,seed=42,learning_rate=.001,
        steps_per_execution=32,optimizer='single Adam over disjoint per-head variables; no shared learned weights',
        tensorflow=tf.__version__,keras=tf.keras.__version__)

def load_joint(stage):
    cp=OUT/(stage+'_checkpoints');state=json.loads((cp/'state.json').read_text())
    assert sha(cp/state['model_file'])==state['checkpoint_sha256']
    model=tf.keras.models.load_model(cp/state['model_file'])
    assert int(model.optimizer.iterations.numpy())==state['optimizer_steps']
    return model,state

def fit(stage):
    announce(stage+':before_cache')
    selected=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selected['reference_hashes']
    target_stage='raw' if stage=='base' else 'calibrated'
    if all(completed(target_stage,n) for n in CANDIDATES):
        state=json.loads((OUT/(stage+'_checkpoints/state.json')).read_text());assert state['completed_epochs']==12
        save(OUT/(stage+'_completed.json'),dict(complete=True,epochs=12,optimizer_steps=state['optimizer_steps'],
            weights={n:json.loads((path(target_stage,n)/'complete.json').read_text())['weights_sha256'] for n in CANDIDATES}))
        print(stage,'already exported');return
    x,y=cache('base' if stage=='base' else 'calibration')
    x._mmap.madvise(mmap.MADV_RANDOM);y._mmap.madvise(mmap.MADV_RANDOM)
    ordered=stage=='base' and (OUT/'arrays/base_ordered/complete.json').exists()
    if ordered:
        marker=json.loads((OUT/'arrays/base_ordered/complete.json').read_text())
        assert marker['original_dataset_sha256']==sha(OUT/'arrays/base/complete.json')
        release_pages(x,y)
        x=np.load(OUT/'arrays/base_ordered/x.npy',mmap_mode='r')
        y=np.load(OUT/'arrays/base_ordered/y.npy',mmap_mode='r')
        x._mmap.madvise(mmap.MADV_SEQUENTIAL);y._mmap.madvise(mmap.MADV_SEQUENTIAL)
    announce(stage+':after_cache')
    config=source_config(stage,len(x)*3);cp=OUT/(stage+'_checkpoints');cp.mkdir(exist_ok=True)
    history={};initial=0;execution_sources=[];resume_epochs=[]
    if (cp/'state.json').exists():
        full,state=load_joint(stage)
        if state['config']!=config:
            migration=json.loads((OUT/'ordered_io_migration.json').read_text())
            assert stage=='base' and ordered and migration['complete']
            assert state['config']['sources']['train.py']==migration['original_train_sha256']
            evidence='ordered_io_migration.json';reason='identical logical sequence; sequential backing files'
            if config['sources']['train.py']!=migration['updated_train_sha256']:
                threading=json.loads((OUT/'execution_threading_migration.json').read_text())
                assert threading['complete'] and threading['prior_execution_train_sha256']==migration['updated_train_sha256']
                assert threading['updated_train_sha256']==config['sources']['train.py']
                evidence='execution_threading_migration.json';reason='CPU scheduling only: intra-op 1, inter-op 7; identical recipes and data'
            left=json.loads(json.dumps(state['config']));right=json.loads(json.dumps(config))
            left['sources'].pop('train.py');right['sources'].pop('train.py');assert left==right
            current_sources=config['sources'];config=state['config']
            execution_sources=state.get('execution_sources',[])
            if not execution_sources or execution_sources[-1]['sources']!=current_sources:
                execution_sources.append(dict(sources=current_sources,reason=reason,
                    evidence_file=evidence,evidence_sha256=sha(OUT/evidence)))
        initial=state['completed_epochs'];history=state['history'];print('Resume',stage,initial,flush=True)
        resume_epochs=state.get('resume_epochs',[])+([initial] if initial<12 else [])
    elif stage=='base':
        announce(stage+':before_build')
        norm=json.loads((OUT/'normalization.json').read_text());full=build_joint(norm['mean'],norm['variance'])
    else:
        bases={n:tf.keras.models.load_model(path('raw',n)/'model.keras',compile=False) for n in CANDIDATES}
        full=build_calibration_joint(bases)
    announce(stage+':after_build');frozen={}
    if stage=='base':
        runner=full;dataset=base_data(x,y,ordered=ordered)
    else:
        frozen={n:weights_digest(full.get_layer('base_'+n)) for n in CANDIDATES}
        fixed=json.loads((OUT/'fixed_complete.json').read_text());assert frozen==fixed['base_weights']
        p=np.load(OUT/'arrays/frozen_probabilities.npy',mmap_mode='r')
        runner=calibration_head(full);dataset=calibration_data(x,y,p)
        assert sum(int(np.prod(v.shape)) for v in full.trainable_variables)==len(CANDIDATES)*196
    announce(stage+':after_dataset')
    steps=config['steps']
    class Checkpoint(tf.keras.callbacks.Callback):
        def on_train_begin(self,logs=None):announce(stage+':train_loop')
        def on_train_batch_begin(self,batch,logs=None):
            if batch in [0,1,20,100] or batch%4096==0:announce(stage+':batch'+str(batch))
        def on_epoch_begin(self,epoch,logs=None):self.start=time.monotonic()
        def on_epoch_end(self,epoch,logs=None):
            for k,v in logs.items():
                assert np.isfinite(v),(k,v);history.setdefault(k,[]).append(float(v))
            assert int(full.optimizer.iterations.numpy())==(epoch+1)*steps
            for n,h in frozen.items():assert weights_digest(full.get_layer('base_'+n))==h
            filename=f'epoch{epoch+1}.keras';tmp=cp/f'epoch{epoch+1}.partial.keras'
            full.save(tmp);sync(cp);tmp.replace(cp/filename)
            save(cp/'state.json',dict(config=config,completed_epochs=epoch+1,history=history,model_file=filename,
                checkpoint_sha256=sha(cp/filename),optimizer_steps=(epoch+1)*steps,epoch_seconds=time.monotonic()-self.start,
                execution_sources=execution_sources,resume_epochs=resume_epochs))
            print('Durable',stage,epoch+1,'/12 seconds',round(time.monotonic()-self.start,1),flush=True)
    print('Fit',stage,'independent heads',len(CANDIDATES),'rows',len(x)*3,'steps',steps,flush=True)
    if initial<12:runner.fit(dataset,epochs=12,initial_epoch=initial,steps_per_epoch=steps,verbose=2,shuffle=False,callbacks=[Checkpoint()])
    assert all(len(v)==12 for v in history.values()) and int(full.optimizer.iterations.numpy())==12*steps
    sample=tf.convert_to_tensor(np.asarray(x[:43]).reshape(-1,WIDTH),tf.float32)
    if stage=='calibration':
        probabilities=tf.stack([full.get_layer('base_'+n)(sample,training=False) for n in CANDIDATES],axis=1)
        a=runner([probabilities,sample],training=False);b=full(sample,training=False)
        for n in CANDIDATES:np.testing.assert_allclose(a[n].numpy(),b[n].numpy(),atol=1e-6,rtol=1e-5)
    for n in CANDIDATES:
        view=full.get_layer('base_'+n) if stage=='base' else tf.keras.Model(full.input,full.output[n],name='calibrated_'+n)
        h=dict(loss=history[n+'_loss'] if stage=='base' else history[n+'_nll'],
            nll=history[n+'_nll'])
        export(view,target_stage,n,h,sample,dict(training_config=config,optimizer_steps=12*steps,
            calibration_parameters=196 if stage=='calibration' else 0,frozen_base_sha256=frozen.get(n),
            execution_sources=execution_sources,resume_epochs=resume_epochs))
    save(OUT/(stage+'_completed.json'),dict(complete=True,epochs=12,optimizer_steps=12*steps,
        weights={n:json.loads((path(target_stage,n)/'complete.json').read_text())['weights_sha256'] for n in CANDIDATES}))
    assert model_hashes()==selected['reference_hashes']

def fixed():
    if (OUT/'fixed_complete.json').exists() and all(completed('calibrated',n) for n in CANDIDATES):
        print('Calibration already complete; no fixed-probability cache required');return
    x,y=cache('calibration');bases={n:tf.keras.models.load_model(path('raw',n)/'model.keras',compile=False) for n in CANDIDATES}
    frozen={n:weights_digest(m) for n,m in bases.items()}
    config=dict(base_weights=frozen,rows=len(x)*3,order='observer permutation seed42 then target0,1,2',
        source_hash=sha(OUT/'arrays/calibration/complete.json'),models=list(CANDIDATES))
    marker=OUT/'fixed_complete.json'
    if marker.exists():assert json.loads(marker.read_text())==config;return
    target=OUT/'arrays/frozen_probabilities.npy';progress=OUT/'fixed_progress.json'
    saved=json.loads(progress.read_text()) if progress.exists() else dict(config=config,cases=0)
    assert saved['config']==config
    if saved['cases']:
        p=np.load(target,mmap_mode='r+')
    else:
        require_free_space(OUT,len(x)*3*len(CANDIDATES)*34*5*4+1024**2)
        p=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(len(x)*3,len(CANDIDATES),34,5))
    inputs=tf.keras.Input((WIDTH,));predict=tf.keras.Model(inputs,{n:m(inputs,training=False) for n,m in bases.items()})
    infer=tf.function(predict,input_signature=[tf.TensorSpec((None,WIDTH),tf.float32)])
    order=np.random.default_rng(42).permutation(len(x))
    for start in range(saved['cases'],len(order),1024):
        ix=order[start:start+1024];rows=np.asarray(x[ix],np.float32).reshape(-1,WIDTH);result=infer(rows)
        for i,n in enumerate(CANDIDATES):
            values=result[n].numpy();np.testing.assert_allclose(values.sum(-1),1,atol=1e-6)
            p[start*3:(start+len(ix))*3,i]=values
        if start%10240==0 or start+len(ix)==len(order):
            p.flush();sync(OUT/'arrays');save(progress,dict(config=config,cases=start+len(ix)))
            print('Frozen probability cases',start+len(ix),'/',len(order),flush=True)
        release_pages(p,x,y)
    save(marker,config)

def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['base','fixed','calibration']);args=a.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(1);tf.config.threading.set_inter_op_parallelism_threads(7)
    tf.keras.utils.set_random_seed(42)
    if args.stage=='fixed':fixed()
    else:fit(args.stage)

if __name__=='__main__':main()
