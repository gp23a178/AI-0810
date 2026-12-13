"""Artifact, split, public-input and feature-ablation checks; no new training."""
from pathlib import Path
import importlib.util
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('quick_run',OUT/'run.py')
quick=importlib.util.module_from_spec(spec);spec.loader.exec_module(quick)
from common import read,save,sha,require_baseline,SEED as REPLAY_SEED
from evaluate import temperature


def main():
    c=read(OUT/'completion.json');p=read(OUT/'protocol.json');s=read(OUT/'model_selection.json')
    assert c['complete'] and c['within_one_hour']
    assert c['source_sha256']==p['source_sha256']==sha(OUT/'run.py')
    assert c['report_sha256']==sha(OUT/'比較結果.txt') and c['results_sha256']==sha(OUT/'results.json')
    assert s['protocol_sha256']==sha(OUT/'protocol.json')
    selected=read(OUT/'test_selection.json')
    assert p['final_selection_sha256']==sha(OUT/'test_selection.json')
    train={g['game_id'] for g in p['train_games']};dev={g['game_id'] for g in p['development_game_index']}
    test={g['game_id'] for g in selected['games']}
    assert len(train)==len(dev)==len(test)==100 and not(train&dev or train&test or dev&test)
    assert not test&set(selected['excluded_ids'])
    assert selected['historical_payloads_checked']==len(selected['excluded_ids'])==4008
    assert len({g['xml_sha256'] for g in selected['games']})==100
    assert min(q.stat().st_mtime_ns for q in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    x=[];extra=[];count=0
    for game in read(OUT/'test_index.json')['games']:
        path=OUT/'test_data'/(game['game_id']+'.npz');meta=read(path.with_suffix('.json'))
        assert sha(path)==game['npz_sha256']==meta['npz_sha256']
        with np.load(path) as d:
            events=d['events'];hidden=(events[:,:,1]==2)&np.isin(events[:,:,0],[1,2,3])
            assert np.all(events[:,:,2][hidden]==0) and np.all(events[:,:,3][hidden]==0)
            assert meta['label_version']==4
            x.append(d['x']);extra.append(d['extra']);count+=len(d['x'])
    x=np.concatenate(x);extra=np.concatenate(extra)
    for name in quick.NAMES:
        with np.load(OUT/(name+'_test_predictions.npz')) as d:
            q,points=d['p'],d['points']
            assert q.shape==(count,3,34,5) and np.isfinite(q).all()
            assert np.all(q>=0) and np.allclose(q.sum(-1),1,atol=1e-6)
            assert np.array_equal(points.sum(-1),extra[:,:3])
            assert np.all(points.sum(1)<=x[:,-35:-1])
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    game=read(quick.OLD/'data/calibration/complete.json')['games'][0]['game_id']+'.npz'
    with np.load(quick.OLD/'data/calibration'/game) as d, np.load(quick.OLD/'predictions/calibration/history_joint'/game) as q:
        xx,ee,events=d['x'][:8].astype(np.float32),d['extra'][:8],d['events'][:8]
        base=temperature(q['p'][:8],s['base_temperature'])
    changed=events.copy();mask=(events[:,:,1]==2)&np.isin(events[:,:,0],[1,2,3])
    changed[:,:,2][mask]=27;changed[:,:,3][mask]=2
    assert np.array_equal(quick.behavior(events),quick.behavior(changed))
    f=quick.features(xx,ee,events,base)
    def infer(fn,v):
        return fn(public_global_features=tf.constant(v['g']),public_tile_features=tf.constant(v['t']),
                  public_log_prior=tf.constant(v['prior']),frozen_base_probabilities=tf.constant(v['base']))['count_probabilities'].numpy()
    results={}
    for name in quick.VARIANTS:
        info=read(OUT/'models'/name/'complete.json')
        assert sha(OUT/'models'/name/'best.weights.h5')==info['weights_sha256']==s['weights'][name]
        fn=tf.saved_model.load(str(OUT/'models'/name/'saved_model')).signatures['serving_default']
        assert not any('teacher' in k or 'truth' in k for k in fn.structured_input_signature[1])
        original=infer(fn,f);perturbed={k:v.copy() for k,v in f.items()}
        if name.startswith('small'):
            perturbed['base']=perturbed['base'][...,::-1].copy();perturbed['t'][:]=0
            assert np.allclose(original,infer(fn,perturbed),atol=1e-7)
        if name=='small_static':
            perturbed['g'][:,614:]+=3
            assert np.allclose(original,infer(fn,perturbed),atol=1e-7)
        if name=='residual_static':
            perturbed['t'][...,22:]+=3
            assert np.allclose(original,infer(fn,perturbed),atol=1e-7)
        results[name]=dict(export_valid=True,teacher_not_in_signature=True,weights_unchanged=True)
    require_baseline()
    assert quick.legacy.code_hashes()==read(quick.OLD/'protocol.json')['sources']
    save(OUT/'integrity.json',dict(complete=True,train_development_test_disjoint=True,
        excluded_prior_games=4008,prior_xml_payloads_checked=4008,fresh_test_games=100,
        fresh_labels_created_after_selection=True,test_positions=count,models=results,
        standalone_models_do_not_use_pretrained_probabilities=True,static_models_ignore_behavior_features=True,
        opponent_hidden_draws_masked=True,behavior_ignores_hidden_draw_content=True,
        physical_allocations_valid=True,production_unchanged=True,prior_study_unchanged=True,
        training_seed=quick.SEED,test_replay_seed=REPLAY_SEED,numpy=np.__version__,tensorflow=tf.__version__,
        notes='Training and new game-selection seed differs from the reused chronological replay sampler seed; all compared models share the same test views.'))
    print('Integrity and public-input checks passed',count,flush=True)


if __name__=='__main__':main()
