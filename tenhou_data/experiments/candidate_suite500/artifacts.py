"""Durable research model exports, kept separate from numerical training code."""
import json,os,tempfile
from pathlib import Path
import numpy as np
import tensorflow as tf
from features import ROOT,OUT,WIDTH,NAMES,save,sync,sha
from prepare import CANDIDATES
from pifw_probability_calibration import weights_digest

def path(stage,name):return OUT/'models'/stage/name

def completed(stage,name):
    p=path(stage,name)
    marker=p/'complete.json'
    if not marker.exists():return False
    d=json.loads(marker.read_text())
    assert sha(p/'model.keras')==d['keras_sha256']
    assert (p/'saved_model/saved_model.pb').stat().st_size
    assert list((p/'saved_model/variables').glob('variables.data-*'))
    return True

def export(model,stage,name,history,sample,metadata=None):
    target=path(stage,name)
    if completed(stage,name):return
    assert not target.exists(),'Partial model export must be examined: '+str(target)
    datasets=json.loads((OUT/'datasets.json').read_text())
    ids=lambda role:sorted(g['game_id'] for g in datasets[role])
    recipe=CANDIDATES.get(name,{})
    manifest=dict(model_name='pifw_research_'+name+'_base500_cal100',model_display_name=recipe.get('label','既存200/500・等重み確率平均'),
        research_only=True,production_predictor_compatible=False,observation_schema='pifw-research-history-summary-v1',
        feature_profile='counts_plus_public_history_summary',feature_names=NAMES,input_width=WIDTH,
        output_classes=[0,1,2,3,4],probability_output='count_probabilities',
        allocation_strategy='max_expected_overlap',base_games=500,calibration_games=100 if stage!='raw' else 0,
        base_train_game_ids=ids('base'),calibration_train_game_ids=ids('calibration') if stage!='raw' else [],
        train_game_ids=sorted(ids('base')+(ids('calibration') if stage!='raw' else [])),
        test_game_ids=ids('final'),development_game_ids=ids('development'),
        base_positions=sum(g['training_rows'] for g in datasets['base']),
        calibration_positions=sum(g['training_rows'] for g in datasets['calibration']) if stage!='raw' else 0,
        test_positions=sum(g['training_rows'] for g in datasets['final']),
        epochs=12 if name!='ensemble' else 0,recipe=recipe,stage=stage,
        tensorflow=tf.__version__,keras=tf.keras.__version__,weights_sha256=weights_digest(model),
        gui_engine_changes=False)
    if metadata:manifest.update(metadata)
    target.parent.mkdir(parents=True,exist_ok=True)
    module=tf.Module();module.model=model
    @tf.function(input_signature=[tf.TensorSpec((None,WIDTH),tf.float32,name='features')])
    def serve(features):
        p=module.model(features,training=False)
        return dict(count_probabilities=p,expected_counts=tf.reduce_sum(p*tf.range(5,dtype=tf.float32),axis=-1))
    with tempfile.TemporaryDirectory(prefix='.candidate-export-',dir=target.parent) as tmp:
        staging=Path(tmp)/name;staging.mkdir()
        model.save(staging/'model.keras')
        tf.saved_model.save(module,str(staging/'saved_model'),signatures={'serving_default':serve})
        restored=tf.keras.models.load_model(staging/'model.keras',compile=False)
        serving=tf.saved_model.load(str(staging/'saved_model')).signatures['serving_default']
        sample=tf.convert_to_tensor(sample,tf.float32)
        p=model(sample,training=False).numpy();np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        np.testing.assert_allclose(p,restored(sample,training=False).numpy(),atol=1e-6,rtol=1e-5)
        output=serving(features=sample)
        np.testing.assert_allclose(p,output['count_probabilities'].numpy(),atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(p@np.arange(5),output['expected_counts'].numpy(),atol=1e-6)
        save(staging/'model.json',manifest);save(staging/'history.json',history)
        save(staging/'complete.json',dict(keras_sha256=sha(staging/'model.keras'),weights_sha256=weights_digest(model)))
        sync(staging);staging.replace(target);sync(target.parent)
    print('Exported',stage,name,flush=True)
