"""Save the predetermined 50/50 probability mixture of the existing 200/500 models."""
import json,os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import numpy as np
import tensorflow as tf
from features import ROOT,OUT,WIDTH,game_arrays,save,sha
from prepare import NAMES,model_hashes
from artifacts import export,completed
from pifw_tehai_yosoku import model_path
import models

def main():
    selection=json.loads((OUT/'selection.json').read_text());assert model_hashes()==selection['reference_hashes']
    if completed('calibrated','ensemble'):print('Fixed ensemble already saved');return
    parents=[]
    for i,n in enumerate(NAMES[2:]):
        model=tf.keras.models.load_model(model_path(n)/'tehai_yosoku.keras',compile=False)
        model.name='frozen_existing_'+str(i);model.trainable=False;parents.append(model)
    inputs=tf.keras.Input((WIDTH,),name='features')
    output=tf.keras.layers.Average()([p(inputs[:,:390],training=False) for p in parents])
    model=tf.keras.Model(inputs,output,name='equal_existing_probability_ensemble')
    assert not model.trainable_variables
    g=json.loads((OUT/'datasets.json').read_text())['calibration'][0];x,y=game_arrays(g)
    sample=tf.convert_to_tensor(np.asarray(x[:43]).reshape(-1,WIDTH),tf.float32)
    expected=sum(p(sample[:,:390],training=False).numpy() for p in parents)/2
    np.testing.assert_allclose(model(sample).numpy(),expected,atol=1e-7)
    export(model,'calibrated','ensemble',dict(loss=[]),sample,dict(epochs=0,trained=False,
        ensemble_parents=NAMES[2:],ensemble_weights=[.5,.5],
        parent_hashes={n:sha(model_path(n)/'tehai_yosoku.keras') for n in NAMES[2:]}))
    save(OUT/'ensemble_completed.json',dict(complete=True,weights=[.5,.5],trained=False))
    assert model_hashes()==selection['reference_hashes']

if __name__=='__main__':main()
