"""Verify split isolation, frozen inference, output support, and the reported scores."""
from pathlib import Path
import importlib.util
import numpy as np

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('methods_run',OUT/'run.py')
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
from common import read,save,sha,require_baseline


def main():
    complete=read(OUT/'completion.json');protocol=read(OUT/'protocol.json');selection=read(OUT/'model_selection.json')
    assert complete['complete'] and complete['within_one_hour']
    assert complete['source_sha256']==protocol['source_sha256']==sha(OUT/'run.py')
    assert complete['report_sha256']==sha(OUT/'比較結果.txt') and complete['results_sha256']==sha(OUT/'results.json')
    assert protocol['previous_source_sha256']==sha(run.PREVIOUS/'run.py')
    assert selection['protocol_sha256']==sha(OUT/'protocol.json')
    assert selection['fixed_backbone_sha256']==sha(run.quick.OLD/'models/history_joint/best.weights.h5')
    for name, expected in selection['fixed_previous_weights'].items():
        assert expected==sha(run.PREVIOUS/'models'/name/'best.weights.h5')
    selected=read(OUT/'test_selection.json');assert protocol['test_selection_sha256']==sha(OUT/'test_selection.json')
    a={g['game_id'] for g in protocol['train']};b={g['game_id'] for g in protocol['development']};c={g['game_id'] for g in selected['games']}
    assert len(a)==len(b)==len(c)==100 and not(a&b or a&c or b&c)
    assert not c&set(selected['excluded_ids'])
    assert selected['historical_payloads_checked']==len(selected['excluded_ids'])
    assert len({g['xml_sha256'] for g in selected['games']})==100
    assert min(p.stat().st_mtime_ns for p in (OUT/'test_data').glob('*.npz')) >= (OUT/'model_selection.json').stat().st_mtime_ns
    index=read(OUT/'test_index.json')['games'];rows={k:[] for k in ('x','extra','events','y')};groups=[]
    for gi,g in enumerate(index):
        path=OUT/'test_data'/(g['game_id']+'.npz');meta=read(path.with_suffix('.json'))
        assert sha(path)==g['npz_sha256']==meta['npz_sha256'] and meta['label_version']==4
        with np.load(path) as d:
            events=d['events'];hidden=(events[:,:,1]==2)&np.isin(events[:,:,0],[1,2,3])
            assert np.all(events[:,:,2][hidden]==0) and np.all(events[:,:,3][hidden]==0)
            for key in rows:rows[key].append(d[key])
            groups.extend([gi]*len(d['x']))
    data={k:np.concatenate(v) for k,v in rows.items()};groups=np.array(groups)
    prior=run.quick.prior(data['x'],data['extra']);result=read(OUT/'results.json')
    assert selection['chosen_on_development']==result['selected_on_development']
    assert selection['chosen_on_development']==min(result['fits'],key=lambda n:result['fits'][n]['development_nll'])
    artifact_hashes={}
    for name in run.NAMES:
        path=OUT/(name+'_predictions.npz');artifact_hashes[path.name]=sha(path)
        with np.load(path) as d:
            p,hands,metrics=d['p'],d['hands'],d['game_metrics']
            assert p.shape==(len(groups),3,34,5) and np.isfinite(p).all()
            assert np.all(p>=0) and np.allclose(p.sum(-1),1,atol=1e-6)
            assert np.all(p[prior<-1e8]<1e-8)
            assert np.any(p[...,4][prior[...,4]>-1e8]>0),'Count 4 must remain a supported output'
            tails=np.flip(np.cumsum(np.flip(p[...,1:],-1),-1),-1)
            assert np.all(np.diff(tails,axis=-1)<=1e-6)
            assert np.array_equal(hands.sum(-1),data['extra'][:,:3])
            assert np.all(hands.sum(1)<=data['x'][:,-35:-1])
            matches=np.minimum(hands,data['y']).sum((1,2))
            nll=-np.log(np.maximum(np.take_along_axis(p,data['y'][...,None],-1)[...,0],1e-10)).sum((1,2))
            for gi in range(100):
                use=groups==gi
                assert metrics[gi,0]==matches[use].sum() and metrics[gi,1]==use.sum()*3
                assert np.isclose(metrics[gi,2],nll[use].sum(),atol=1e-3)
            assert np.isclose(metrics[:,0].sum()/metrics[:,1].sum(),result['models'][name]['matches']['value'])
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
    with np.load(OUT/'base_predictions.npz') as d:base=d['p'][:8]
    public=dict(x=data['x'][:8].astype(np.float32),extra=data['extra'][:8],events=data['events'][:8],base=base)
    body,_=run.build_backbone(public);h=run.context(body,public)
    norm=read(OUT/'representation_normalization.json')
    f=run.inputs(public,h,np.array(norm['mean'],np.float32),np.array(norm['scale'],np.float32))
    # It is possible to compute every feature without providing a y/teacher field.
    assert 'y' not in public
    for name in run.VARIANTS:
        info=read(OUT/'models'/name/'complete.json')
        assert sha(OUT/'models'/name/'best.weights.h5')==info['weights_sha256']==selection['model_weights'][name]
        fn=tf.saved_model.load(str(OUT/'models'/name/'saved_model')).signatures['serving_default']
        assert set(fn.structured_input_signature[1])=={'public_features','public_log_prior','frozen_probabilities'}
        def infer(t):return fn(public_features=tf.constant(t),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
        actual=infer(f['t'])
        with np.load(OUT/(name+'_predictions.npz')) as d:assert np.allclose(actual,d['p'][:8],atol=1e-5)
        changed=f['t'].copy()
        if not info['feature_groups']['structure']:changed[...,40:76]+=3
        if not info['feature_groups']['latent']:changed[...,76:]+=3
        assert np.allclose(actual,infer(changed),atol=1e-7),'Masked feature group changed inference'
    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']
    previous=read(run.PREVIOUS/'completion.json');assert previous['report_sha256']==sha(run.PREVIOUS/'比較結果.txt')
    assert not list(OUT.rglob('*.tmp'))
    save(OUT/'integrity.json',dict(complete=True,excluded_prior_games=len(selected['excluded_ids']),test_games=100,
        train_development_test_disjoint=True,final_created_after_model_selection=True,
        count_classes_0_to_4_supported=True,physical_allocations_valid=True,reported_metrics_recomputed=True,
        masked_feature_groups_verified=True,export_predictions_match_saved_results=True,
        actual_opponent_hands_not_used_for_frozen_context=True,opponent_draws_and_red_flags_hidden=True,
        artifact_hashes=artifact_hashes,production_unchanged=True,previous_studies_unchanged=True,
        tensorflow=tf.__version__,numpy=np.__version__))
    print('All checks passed',len(groups),'positions',len(run.NAMES),'models',flush=True)


if __name__=='__main__':main()
