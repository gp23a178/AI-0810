"""Compare deterministic forward/loss/gradients across CPU thread schedules."""
import os,sys,json
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from features import OUT,WIDTH,save,release_pages
import models

def main():
    mode=sys.argv[1];assert mode in ['reference','check']
    tf.config.threading.set_intra_op_parallelism_threads(2 if mode=='reference' else 1)
    tf.config.threading.set_inter_op_parallelism_threads(4 if mode=='reference' else 7)
    state=json.loads((OUT/'base_checkpoints/state.json').read_text())
    m=tf.keras.models.load_model(OUT/'base_checkpoints'/state['model_file'])
    x=np.load(OUT/'arrays/base_ordered/x.npy',mmap_mode='r');y=np.load(OUT/'arrays/base_ordered/y.npy',mmap_mode='r')
    a=np.array(x[:43]).reshape(-1,WIDTH)[:128];b=np.array(y[:43]).reshape(-1,34)[:128]
    release_pages(x,y);del x,y
    inputs={n:a for n in ['common','rare','suit']}
    @tf.function
    def calculation():
        with tf.GradientTape() as tape:
            p=m(inputs,training=False);losses=[]
            for n,r in models.CANDIDATES.items():
                loss=models.CumulativeAuxiliaryLoss(r['tail_weight']) if r['tail_weight'] else tf.keras.losses.SparseCategoricalCrossentropy()
                losses.append(loss(b,p[n]))
            loss=tf.add_n(losses+m.losses)
        return loss,[p[n] for n in models.CANDIDATES],tape.gradient(loss,m.trainable_variables)
    values=[v.numpy() for v in tf.nest.flatten(calculation())]
    file=OUT/'thread_execution_reference.npz'
    if mode=='reference':
        np.savez(file,**{f'a{i}':v for i,v in enumerate(values)})
        with file.open('rb') as f:os.fsync(f.fileno())
    else:
        reference=np.load(file);errors=[]
        for i,v in enumerate(values):
            np.testing.assert_allclose(v,reference[f'a{i}'],atol=2e-6,rtol=2e-4)
            errors.append(float(np.max(np.abs(v-reference[f'a{i}']))))
        save(OUT/'thread_execution_verified.json',dict(complete=True,maximum_absolute_difference=max(errors),
            rtol=2e-4,atol=2e-6,training_dropout_disabled=True,weights_unchanged=True,
            original_intra_inter=[2,4],updated_intra_inter=[1,7],checkpoint_sha256=state['checkpoint_sha256']))
        print('Thread execution forward/loss/gradient parity',max(errors),flush=True)
if __name__=='__main__':main()
