"""Fit five-class public-signal calibration; freeze the existing 200-game network."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
os.environ.setdefault('CUDA_VISIBLE_DEVICES','-1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import tensorflow as tf
from pifw_count_distribution import expected_counts
from pifw_probability_calibration import build_calibrated_model,frozen_base,weights_digest
from pifw_dataset_cache import preprocessing_hash,tensor_chunks,release_pages
from pifw_moderu_seisei import fit_discard_pattern
from pifw_tehai_yosoku import model_path

BASE_NAME='pifw_count_distribution_0to4_200'
NAME='pifw_count_distribution_calibrated_max_overlap_200'
OUT=Path(__file__).resolve().parent
CACHE=ROOT/'tenhou_data/experiments/high_dan_200/converted_extra/feature_cache'
TARGET=ROOT/'tenhou_data/models/200_games'/NAME
from pifw_maintenance_records import completed_model
if completed_model(TARGET):
    print('Completed model already exists; no cache regeneration required:',TARGET,flush=True)
    sys.exit(0)
base=json.loads((model_path(BASE_NAME)/'model.json').read_text())
stamp=json.loads((CACHE/'dataset_complete.json').read_text())
shuffle=json.loads((CACHE/'shuffle_complete.json').read_text())
assert set(stamp['ids'])==set(base['train_game_ids'])
assert not set(stamp['ids']) & set(base['test_game_ids'])
assert stamp['source_hash']==preprocessing_hash()
assert shuffle['dataset_hash']==hashlib.sha256((CACHE/'dataset_complete.json').read_bytes()).hexdigest()
order=np.random.default_rng(base['seed']).permutation(stamp['rows'])
assert shuffle['order_hash']==hashlib.sha256(order.tobytes()).hexdigest()
x=np.load(CACHE/'shuffled_features.npy',mmap_mode='r')
y=np.load(CACHE/'shuffled_labels.npy',mmap_mode='r')
assert x.shape==(base['train_positions']*4,3,390) and y.shape==(len(x),3,34)
assert x.dtype==y.dtype==np.uint8
x=x.reshape(-1,390); y=y.reshape(-1,34)
assert len(x)==base['train_target_rows']==2575440
config={k:base[k] for k in ['train_game_ids','test_game_ids','feature_names','seed','epochs','width','learning_rate','batch_size']}
config.update(model_name=NAME,loss='sparse_categorical_crossentropy',dataset_hash=shuffle['dataset_hash'])
config.update(calibration_regularization=1e-5,calibration_features=6,calibration_classes=5,
              calibration_trainable_parameters=28,frozen_base_model=BASE_NAME)
config_path=OUT/'training_config.json'
if config_path.exists() and json.loads(config_path.read_text())!=config:
    raise ValueError('Existing experiment config differs')
config_path.write_text(json.dumps(config,ensure_ascii=False,indent=2))
if TARGET.exists():
    print('Completed model already exists:',TARGET,flush=True)
    sys.exit(0)
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.keras.utils.set_random_seed(base['seed'])
cp=OUT/'checkpoints'; cp.mkdir(exist_ok=True)
state_path=cp/'state.json'
history={}; initial_epoch=0; resume_epochs=[]
steps=(len(x)+base['batch_size']-1)//base['batch_size']
if state_path.exists():
    state=json.loads(state_path.read_text())
    assert state['config']==config
    initial_epoch=state['completed_epochs'];history=state['history']
    model=tf.keras.models.load_model(cp/state['model_file'])
    assert int(model.optimizer.iterations.numpy())==initial_epoch*steps
    assert model.output_shape==(None,34,5)
    assert all(len(v)==initial_epoch for v in history.values())
    resume_epochs=state.get('resume_epochs',[])+[initial_epoch]
    print('Resuming completed epoch',initial_epoch,flush=True)
else:
    tf.keras.utils.set_random_seed(base['seed'])
    original=tf.keras.models.load_model(model_path(BASE_NAME)/'tehai_yosoku.keras')
    (OUT/'frozen_base_hash.txt').write_text(weights_digest(original))
    model=build_calibrated_model(original,base['feature_names'],base['learning_rate'],1e-5)
expected_base_hash=(OUT/'frozen_base_hash.txt').read_text()
assert weights_digest(frozen_base(model))==expected_base_hash
assert sum(int(np.prod(v.shape)) for v in model.trainable_variables)==28
options=tf.data.Options();options.threading.private_threadpool_size=1

def data():
    dataset=tf.data.Dataset.from_generator(lambda:tensor_chunks(x,y),output_signature=(
        tf.TensorSpec((None,390),tf.uint8),tf.TensorSpec((None,34),tf.uint8))).unbatch()
    dataset=dataset.apply(tf.data.experimental.assert_cardinality(len(x)))
    return dataset.shuffle(min(len(x),32768),seed=base['seed']).batch(base['batch_size']).with_options(options)

full_model=model
class SaveEpoch(tf.keras.callbacks.Callback):
    def on_epoch_end(self,epoch,logs=None):
        assert weights_digest(frozen_base(full_model))==expected_base_hash
        for key,value in (logs or {}).items(): history.setdefault(key,[]).append(float(value))
        name=f'epoch{epoch+1}.keras';temp=cp/f'epoch{epoch+1}.partial.keras'
        full_model.save(temp);temp.replace(cp/name)
        state=dict(config=config,completed_epochs=epoch+1,model_file=name,history=history,
                   optimizer_steps=int(full_model.optimizer.iterations.numpy()),resume_epochs=resume_epochs)
        temp=cp/'state.partial.json';temp.write_text(json.dumps(state));temp.replace(state_path)
        print(f'Saved completed epoch {epoch+1}',flush=True)

print('Frozen base NN; trainable five-class correction parameters: 28',flush=True)
print('Training games 200, positions',base['train_positions'],'rows',len(x),'features 390',flush=True)
from pifw_calibration_cache import cached_calibration_inputs,calibration_chunks,head_training_model
fixed_p,fixed_f=cached_calibration_inputs(model,x,OUT/'fixed_inputs',config['dataset_hash'],expected_base_hash)
head=head_training_model(model)
head_data=tf.data.Dataset.from_generator(lambda:calibration_chunks(fixed_p,fixed_f,y),
    output_signature=((tf.TensorSpec((None,34,5),tf.float32),tf.TensorSpec((None,34,6),tf.float32)),
                      tf.TensorSpec((None,34),tf.uint8))).unbatch()
head_data=head_data.apply(tf.data.experimental.assert_cardinality(len(x)))
head_data=head_data.shuffle(min(len(x),32768),seed=base['seed']).batch(base['batch_size']).with_options(options)
head.fit(head_data,epochs=base['epochs'],initial_epoch=initial_epoch,verbose=2,callbacks=[SaveEpoch()],shuffle=False)
assert len(history['loss'])==12 and int(model.optimizer.iterations.numpy())==12*steps

assert weights_digest(frozen_base(model))==expected_base_hash
release_pages(x,y)
parent_name='pifw_count_distribution_max_overlap_200'
manifest=json.loads((model_path(parent_name)/'model.json').read_text())
calibration=model.get_layer('five_class_calibration').adjustment.get_weights()
manifest.update(model_name=NAME,parent_model=parent_name,probability_parent_model=BASE_NAME,
    calibration_epochs=12,calibration_learning_rate=base['learning_rate'],calibration_regularization=1e-5,
    calibration_trainable_parameters=28,calibration_reference_count=0,
    calibration_signal_names=['same_tile_discard','nearby_discard','river_suit_bias','meld_suit_bias',
                              'river_suit_bias_phase','meld_suit_bias_phase'],
    calibration_weights=[v.tolist() for v in calibration],calibration_resume_epochs=resume_epochs,
    frozen_base_weights_sha256=expected_base_hash,retrained_base_network=False,
    calibration_execution='cached fixed probabilities and public signals',
    history_stage='five_class_calibration_only',probability_stage='after_five_class_public_signal_calibration',
    distribution_used_for_allocation='calibrated_count_probabilities',
    output_meaning='calibrated probabilities for 0..4 copies and their expected counts')
manifest.pop('discard_pattern',None)
export=tf.Module();export.model=model
@tf.function(input_signature=[tf.TensorSpec((None,390),tf.float32,name='features')])
def serve(features):
    probabilities=export.model(features,training=False)
    return {'count_probabilities':probabilities,
            'expected_counts':tf.reduce_sum(probabilities*tf.range(5,dtype=tf.float32),axis=-1)}
TARGET.parent.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryDirectory(prefix='.count-distribution-export-',dir=TARGET.parent) as temp:
    staging=Path(temp)/NAME;staging.mkdir()
    model.save(staging/'tehai_yosoku.keras')
    (staging/'base_history.json').write_text((model_path(BASE_NAME)/'history.json').read_text())
    tf.saved_model.save(export,str(staging/'saved_model'),signatures={'serving_default':serve})
    sample=np.array(x[:128],dtype=np.float32)
    signature=tf.saved_model.load(str(staging/'saved_model')).signatures['serving_default']
    p=signature(features=sample)['count_probabilities'].numpy()
    restored=tf.keras.models.load_model(staging/'tehai_yosoku.keras')
    np.testing.assert_allclose(p,restored(sample,training=False).numpy(),rtol=1e-5,atol=1e-6)
    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
    np.testing.assert_allclose(expected_counts(p),signature(features=sample)['expected_counts'].numpy(),rtol=1e-5,atol=1e-6)
    for name,value in [('model.json',manifest),('history.json',history)]:
        (staging/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    staging.rename(TARGET)
print('Completed five-class calibrated overlap model:',TARGET,flush=True)
