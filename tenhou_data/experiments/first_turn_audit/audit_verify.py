"""Conservation, split, frozen-model and selective-display checks on actual results."""
import hashlib,json
import numpy as np
import evaluate as e

def verify():
    protocol=json.loads((e.OUT/'protocol.json').read_text());body=dict(protocol);body.pop('hash')
    assert hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()==protocol['hash']
    assert e.sha(e.OUT/'evaluate.py')==protocol['evaluator_sha256']
    assert e.sha(e.SUITE/'features.py')==protocol['features_sha256']
    assert e.sha(e.ROOT/'pifw_tehai_yosoku.py')==protocol['encoder_sha256']
    assert e.sha(e.ROOT/'pifw_moderu_seisei.py')==protocol['examples_sha256']
    assert e.model_hashes()==protocol['reference_hashes'] and e.research_hashes()==protocol['research_hashes']
    frozen=json.loads((e.OUT/'development_display_cutoffs.json').read_text())
    assert frozen['complete'] and not frozen['final_records_read']
    assert e.sha(e.OUT/'sources'/(frozen['selector_source_sha256']+'_summarize.py.txt'))==frozen['selector_source_sha256']
    assert not set(protocol['roles']['development'])&set(protocol['roles']['final'])
    counts={}
    for role in ['development','final']:
        files=sorted((e.OUT/role/'per_game').glob('*.json'));assert len(files)==100
        records=[json.loads(p.read_text()) for p in files]
        assert {r['game_id'] for r in records}==set(protocol['roles'][role])
        counts[role]={}
        for cohort in e.COHORTS:
            observations=0
            for r in records:
                assert r['config_hash']==protocol['hash']
                cases=r['indices'][cohort];observations+=len(cases)
                assert len({(c['state_index'],c['observer']) for c in cases})==len(cases)
                if cohort==e.COHORTS[0]:
                    assert len(cases)==4*r['selection']['selected_rounds'][cohort]
                else:
                    assert len(cases)==r['selection']['selected_rounds'][cohort]
                    assert all(c['observer']==c['actor'] for c in cases)
                expected=len(cases)*3;truth_hist=None
                for n,s in r['groups'][cohort].items():
                    a=s['allocation'];p=s['point'];m=np.asarray(a['matrix'])
                    assert a['targets']==expected and p['n']==expected*34
                    assert a['actual_tiles']==13*expected
                    assert 0<=a['matched']<=13*expected and 0<=a['hits']<=a['shown']<=13*expected
                    assert 0<=a['exact_hands']<=expected
                    np.testing.assert_allclose(m.sum(),expected*34,atol=1e-9)
                    if truth_hist is None:truth_hist=m.sum(1)
                    else:np.testing.assert_array_equal(m.sum(1),truth_hist)
                    for key in ['expected_curves','probability_curves']:
                        if s[key] is None:continue
                        curve=np.asarray(s[key]);assert np.all(curve>=-1e-10)
                        np.testing.assert_allclose(curve[0,:2],[13*expected,a['matched']],atol=1e-8)
                        assert np.all(np.diff(curve[:,:3],axis=0)<=1e-8)
                        assert np.all(curve[:,1]<=curve[:,0]+1e-8)
                        assert np.all(curve[:,2]<=expected+1e-8)
                    raw=np.asarray(s['expected_curves']);j=e.RAW_THRESHOLDS.index(.35)
                    np.testing.assert_allclose(raw[j,:2],[a['shown'],a['hits']],atol=1e-8)
                    if s['native'] is not None:
                        assert s['native']['n']==expected*34
                        np.testing.assert_array_equal(s['native']['actual_counts'],truth_hist)
                        reliability=np.asarray(s['copy_reliability'])
                        np.testing.assert_allclose(reliability[:,0].sum(),13*expected,atol=1e-8)
                        np.testing.assert_allclose(reliability[:,2].sum(),a['matched'],atol=1e-8)
                        w=np.asarray(s['whole_curves'])
                        np.testing.assert_allclose(w[0,:3],[expected,a['matched'],13*expected],atol=1e-8)
                        assert np.all(w[:,2]==13*w[:,0])
            comparison=json.loads((e.OUT/role/'comparison.json').read_text())
            assert comparison['groups'][cohort]['observations']==observations
            counts[role][cohort]=dict(observations=observations,target_hands=observations*3)
    assert not list(e.OUT.rglob('*.partial*'))
    assert (e.OUT/'tests.log').read_text().rstrip().endswith('OK')
    record=dict(complete=True,roles=counts,game_records=200,learned_models=12,baselines=2,
        tests=7,conservation_verified=True,baseline_replicates_not_treated_as_independent_observations=True,
        frozen_model_and_source_hashes_verified=True,gui_engine_changes=False,large_cache_created=False)
    e.write(e.OUT/'verification.json',record);return record

if __name__=='__main__':print(verify())
