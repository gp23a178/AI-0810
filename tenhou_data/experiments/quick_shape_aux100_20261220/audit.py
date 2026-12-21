"""Research validity checks without changing models or production."""
import os,h5py
from common_new import *
def main():
    old=legacy();d=load_public_role('train');f=load_features('train')
    sample={k:v[:8].copy() for k,v in d.items()};sample['base']=f['base'][:8].copy()
    a=old.features(sample);sample['y']=np.zeros_like(sample['y']);b=old.features(sample)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    assert all(np.allclose(a[k],f[k][:8],atol=1e-7) for k in a)
    split=read(OUT/'datasets.json');history=read(OUT/'history_evidence.json')
    assert not set(history['excluded_ids'])&{g['game_id'] for g in split['final']}
    assert not set(history['possible_xml_hashes'])&{g['xml_sha256'] for g in split['final']}
    for x,y in [('train','development'),('train','final'),('development','final')]:
        assert not {g['game_id'] for g in split[x]}&{g['game_id'] for g in split[y]}
        assert not {g['xml_sha256'] for g in split[x]}&{g['xml_sha256'] for g in split[y]}
    assert baseline_hashes()==split['baseline_hashes']
    if (OUT/'models_frozen.json').exists():
        frozen=read(OUT/'models_frozen.json')
        for p,h in read(OUT/'protocol.json')['sources'].items():assert sha(ROOT/p)==h
        for p,h in frozen['export_hashes'].items():assert sha(OUT/p)==h
        for config in NAMES:
            for seed in SEEDS:
                with h5py.File(OUT/'models'/config/str(seed)/'final.weights.h5') as h:
                    vals=[];h.visititems(lambda n,o:vals.append(np.isfinite(o[:]).all()) if isinstance(o,h5py.Dataset) else None)
                    assert all(vals)
        hashes={seed:[frozen['fits'][f'{c}_{seed}']['initial_weights_sha256'] for c in NAMES] for seed in SEEDS}
        assert all(len(set(v))==1 for v in hashes.values())
    if (OUT/'final_prepared.json').exists():
        assert read(OUT/'models_frozen.json')['timestamp']<read(OUT/'evaluation_frozen.json')['timestamp']<read(OUT/'final_prepared.json')['timestamp']
        assert read(OUT/'evaluation_frozen.json')['score_sha256']==sha(OUT/'score.py')
        for role in ('train','development','final'):
            d=load_public_role(role)
            assert np.all(d['events'][:,:,2][(d['events'][:,:,1]==2)&(d['events'][:,:,0]!=0)]==0)
    save(OUT/'input_audit.json',dict(teacher_perturbation_leaves_input_unchanged=True,cached_features_reproduce=True,split_overlap=0,final_id_and_xml_historical_overlap=0,production_unchanged=True,checked_timestamp=time.time()))
    status('audit_passed')
if __name__=='__main__':main()
