"""Disposable execution benchmark; never save or evaluate fitted benchmark weights."""
import os,time,json,sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
import numpy as np
import tensorflow as tf
from features import OUT,save,release_pages,WIDTH
import models

def main():
    mode=sys.argv[1];assert mode in ['normal','xla','threads','parity']
    tf.config.threading.set_intra_op_parallelism_threads(1 if mode=='threads' else 2)
    tf.config.threading.set_inter_op_parallelism_threads(7 if mode=='threads' else 4)
    tf.keras.utils.set_random_seed(42)
    state=json.loads((OUT/'base_checkpoints/state.json').read_text())
    model=tf.keras.models.load_model(OUT/'base_checkpoints'/state['model_file'])
    model.jit_compile=mode=='xla'
    x=np.load(OUT/'arrays/base_ordered/x.npy',mmap_mode='r')
    y=np.load(OUT/'arrays/base_ordered/y.npy',mmap_mode='r')
    a=np.array(x[:43]).reshape(-1,WIDTH)[:128];b=np.array(y[:43]).reshape(-1,34)[:128]
    release_pages(x,y);del x,y
    inputs={n:a for n in ['common','rare','suit']}
    truth={n:b for n in models.CANDIDATES}
    if mode=='parity':
        def calculation():
            with tf.GradientTape() as tape:
                p=model(inputs,training=False)
                losses=[]
                for n,recipe in models.CANDIDATES.items():
                    loss=models.CumulativeAuxiliaryLoss(recipe['tail_weight']) if recipe['tail_weight'] else tf.keras.losses.SparseCategoricalCrossentropy()
                    losses.append(loss(truth[n],p[n]))
                loss=tf.add_n(losses+model.losses)
            return loss,[p[n] for n in models.CANDIDATES],tape.gradient(loss,model.trainable_variables)
        reference=tf.function(calculation,jit_compile=False)()
        compiled=tf.function(calculation,jit_compile=True)()
        errors=[]
        for left,right in zip(tf.nest.flatten(reference),tf.nest.flatten(compiled)):
            np.testing.assert_allclose(left.numpy(),right.numpy(),rtol=2e-4,atol=2e-6)
            errors.append(float(np.max(np.abs(left.numpy()-right.numpy()))))
        save(OUT/'execution_benchmark_parity.json',dict(complete=True,maximum_absolute_difference=max(errors),
            rtol=2e-4,atol=2e-6,training_dropout_disabled=True,weights_unchanged=True))
        print('XLA forward/loss/gradient parity',max(errors),flush=True);return
    dataset=tf.data.Dataset.from_tensors((inputs,truth)).repeat()
    opt=tf.data.Options();opt.threading.private_threadpool_size=1;dataset=dataset.with_options(opt)
    timings=[]
    for index in range(3):
        start=time.monotonic()
        h=model.fit(dataset,steps_per_epoch=512,epochs=1,verbose=0).history
        timings.append(time.monotonic()-start)
        assert all(np.isfinite(v).all() for v in h.values())
        print(mode,index,timings[-1],flush=True)
    save(OUT/('execution_benchmark_'+mode+'.json'),dict(mode=mode,seconds_per_512_steps=timings,
        disposable_weights=True,starting_epoch=state['completed_epochs'],batch_size=128,
        optimizer_steps=int(model.optimizer.iterations.numpy()),tensorflow=tf.__version__))

if __name__=='__main__':main()
