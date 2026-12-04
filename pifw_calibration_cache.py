"""Cache fixed-network probabilities and public signals; train the identical small calibrator."""
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from pifw_dataset_cache import release_pages
from pifw_probability_calibration import frozen_base,PublicDiscardSignals
from pifw_maintenance_records import require_free_space


def cached_calibration_inputs(model,x,directory,dataset_hash,frozen_hash):
    directory=Path(directory);directory.mkdir(exist_ok=True)
    stamp={'rows':len(x),'dataset_hash':dataset_hash,'frozen_hash':frozen_hash,
           'signal_hash':hashlib.sha256(inspect.getsource(PublicDiscardSignals).encode()).hexdigest()}
    marker=directory/'complete.json'
    if marker.exists() and json.loads(marker.read_text())==stamp:
        return np.load(directory/'probabilities.npy',mmap_mode='r'),np.load(directory/'signals.npy',mmap_mode='r')
    require_free_space(directory,len(x)*34*(5+6)*4)
    p=np.lib.format.open_memmap(directory/'probabilities.npy',mode='w+',dtype=np.float32,shape=(len(x),34,5))
    f=np.lib.format.open_memmap(directory/'signals.npy',mode='w+',dtype=np.float32,shape=(len(x),34,6))
    base=frozen_base(model);signals=model.get_layer('public_discard_signals')
    for start in range(0,len(x),2048):
        batch=np.asarray(x[start:start+2048],dtype=np.float32)
        p[start:start+len(batch)]=base(batch,training=False).numpy()
        f[start:start+len(batch)]=signals(batch).numpy()
        if start%(2048*64)==0:
            p.flush();f.flush();release_pages(p,f,x)
            print(f'Cached fixed calibration inputs: {min(start+len(batch),len(x))}/{len(x)}',flush=True)
    p.flush();f.flush();release_pages(p,f,x)
    temp=directory/'complete.partial.json';temp.write_text(json.dumps(stamp));temp.replace(marker)
    return p,f


def calibration_chunks(p,f,y,chunk_rows=2048):
    for start in range(0,len(p),chunk_rows):
        yield ((np.array(p[start:start+chunk_rows]),np.array(f[start:start+chunk_rows])),
               np.array(y[start:start+chunk_rows]))
        release_pages(p,f,y)


def head_training_model(model):
    p=tf.keras.Input((34,5),name='fixed_probabilities')
    f=tf.keras.Input((34,6),name='fixed_public_signals')
    output=model.get_layer('five_class_calibration')([p,f])
    head=tf.keras.Model([p,f],output)
    constant=float(sum(float(v.numpy()) for v in frozen_base(model).losses))
    def same_loss_with_frozen_constant(actual,predicted):
        return tf.keras.losses.sparse_categorical_crossentropy(actual,predicted)+constant
    head.compile(optimizer=model.optimizer,loss=same_loss_with_frozen_constant,
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='count_accuracy')])
    return head
