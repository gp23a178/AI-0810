"""Public-only, frozen-source and prediction integrity checks."""
import time
from common_new import *
def main(final=False):
    old=legacy();data=load_public_role('train');features=load_features('train')
    d={k:v[:8].copy() for k,v in data.items()};d['base']=features['base'][:8].copy()
    a=old.features(d);d['y']=np.zeros_like(d['y']);b=old.features(d)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    split=read(OUT/'datasets.json');history=read(OUT/'history_evidence.json')
    assert not set(history['excluded_ids'])&{g['game_id'] for g in split['final']}
    assert not set(history['possible_xml_hashes'])&{g['xml_sha256'] for g in split['final']}
    for role in ('train','development'):
        assert not {g['game_id'] for g in split[role]}&{g['game_id'] for g in split['final']}
        assert not {g['xml_sha256'] for g in split[role]}&{g['xml_sha256'] for g in split['final']}
    for name,h in read(OUT/'pair_checks.json')['generator_hashes'].items():assert sha(ROOT/name)==h
    for name,h in read(OUT/'protocol.json')['sources'].items():assert sha(ROOT/name)==h
    frozen=read(OUT/'models_frozen.json')
    assert frozen['protocol_sha256']==sha(OUT/'protocol.json')
    for name,h in frozen['export_hashes'].items():assert sha(OUT/name)==h
    for seed in SEEDS:assert len({frozen['fits'][f'{c}_{seed}']['initial_weights_sha256'] for c in NAMES})==1
    assert sha(OUT/'train_pairs.npz')==read(OUT/'pair_checks.json')['pairs_sha256']
    with np.load(OUT/'train_pairs.npz') as z:assert np.all(z['gain'][z['mask']>0]>0)
    assert baseline_hashes()==split['baseline_hashes']
    record=dict(teacher_labels_do_not_affect_features=True,split_id_and_xml_overlap=0,historical_final_overlap=0,pairs_training_only=True,pair_teachers_positive_gain=True,initial_weights_same_within_seed=True,sources_and_frozen_models_unchanged=True,production_unchanged=True,timestamp=time.time())
    if final:
        assert read(OUT/'evaluation_frozen.json')['timestamp']<min(q.stat().st_mtime for q in (OUT/'final_data').glob('*.json'))
        d=load_public_role('final');assert np.all(d['events'][:,:,2][(d['events'][:,:,1]==2)&(d['events'][:,:,0]!=0)]==0)
        for config in NAMES:
            for seed in SEEDS:
                with np.load(OUT/'predictions'/f'{config}_{seed}.npz') as z:
                    h=z['hands'];r=z['game_metrics'];true=d['y'].astype(int)
                    assert np.array_equal(h.sum(-1),d['extra'][:,:3])
                    assert np.all(h.sum(1)<=d['x'][:,-35:-1]) and np.all(h<=4)
                    matches=np.minimum(h,true).sum((1,2))
                    for gi in range(50):assert matches[d['game']==gi].sum()==r[gi,0]
                    miss=np.maximum(true-h.astype(int),0);first=((true>0)&(h==0)).sum()
                    assert int(r[:,8].sum())==first and int(r[:,9].sum())==miss.sum()-first
        record['all9_saved_hand_metrics_reproduce']=True;record['physical_constraint_violations']=0;record['hidden_opponent_draws_unknown']=True
    save(OUT/('final_verification.json' if final else 'input_audit.json'),record);print('verified',final)
if __name__=='__main__':
    import sys
    main(len(sys.argv)>1)
