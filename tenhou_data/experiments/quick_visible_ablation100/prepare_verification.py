"""Adapt read-only verification to the visible-feature partition."""
from pathlib import Path
import os
out=Path(__file__).resolve().parent
s=(out.parent/'quick_structure_ablation100/verify.py').read_text()
s=s.replace("assert sorted(i for v in run.GROUPS.values() for i in v)==list(range(36))", "assert sorted(i for v in run.GROUPS.values() for i in v)==list(range(8,20))+list(range(32,35))\n    assert all(len(v)==5 for v in run.GROUPS.values())")
s=s.replace("['base','previous_full']+", "['base','previous_full','previous_v','previous_selected']+")
s=s.replace("values['PRV']", "values['HDM']")
s=s.replace("    selected=read(OUT/'test_selection.json')", "    for name,directory in run.reference_directories().items():\n        assert selection['reference_weights'][name]==sha(directory/'best.weights.h5')\n    selected=read(OUT/'test_selection.json')")
s=s.replace("    prior=run.quick.prior", "    assert len(selected['excluded_ids'])>=4308\n    old_protocol=read(run.PRIOR/'protocol.json')\n    assert protocol['train']==old_protocol['train'] and protocol['development']==old_protocol['development']\n    assert protocol['training_position_seed']==old_protocol['training_position_seed']\n    prior=run.quick.prior")
s=s.replace("    backbone=tf.saved_model.load", """    # Independently verify the five features of each group against raw public inputs.
    x=public['x'];idx=run.quick.FEATURES.index('own_1')
    own=np.broadcast_to(x[:,None,idx:idx+34],(len(x),3,34))
    river=np.stack([x[:,run.quick.FEATURES.index(f'seat{j}_river_1'):run.quick.FEATURES.index(f'seat{j}_river_1')+34] for j in (1,2,3)],1)
    meld=np.stack([x[:,run.quick.FEATURES.index(f'seat{j}_meld_1'):run.quick.FEATURES.index(f'seat{j}_meld_1')+34] for j in (1,2,3)],1)
    for group,raw in [('H',own),('D',river),('M',meld)]:
        expected=np.zeros((len(x),3,34,5),np.float32)
        for kind in range(34):
            for oi,offset in enumerate([-2,-1,1,2]):
                near=kind+offset
                if kind<27 and 0<=near<27 and near//9==kind//9:expected[:,:,kind,oi]=raw[:,:,near]/4
        expected[...,4]=raw/4
        assert np.array_equal(f['t'][...,40+np.array(run.GROUPS[group])],expected)
    backbone=tf.saved_model.load""")
s=s.replace("    require_baseline();assert", """    for reference,directory in run.reference_directories().items():
        fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
        p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
        with np.load(OUT/'predictions'/f'{reference}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    require_baseline();assert""")
s=s.replace("for group,raw in", "for group_name,raw in").replace("run.GROUPS[group])],expected", "run.GROUPS[group_name])],expected")
s=s.replace("    save(OUT/'integrity.json',dict(complete=True", "    assert len(group)==len(data['x'])==r['positions']\n    save(OUT/'integrity.json',dict(complete=True,verification_source_sha256=sha(Path(__file__))")
s=s.replace("data_splits_disjoint=True", "raw_public_group_values_verified=True,same_training_and_development_as_prior=True,reference_exports_verified=True,data_splits_disjoint=True")
compile(s,str(out/'verify.py'),'exec')
with (out/'verify.py').open('w',encoding='utf-8') as f:f.write(s);f.flush();os.fsync(f.fileno())
print('Verification prepared')
