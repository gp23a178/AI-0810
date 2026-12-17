"""Create the D/E integrity audit from the prior independent scoring audit."""
from pathlib import Path
import os
OUT=Path(__file__).resolve().parent
src=(OUT.parent/'quick_river_neighborhood100/verify.py').read_text()
def replace(a,b):
    global src
    assert a in src,a
    src=src.replace(a,b)
replace("'river_neighborhood_verify'","'river_attention_verify'")
replace("done['trained_models']==9","done['trained_models']==6 and done['frozen_abc_models']==9")
replace("pre['head_sha256']==sha(OUT/'head.py')", "pre['head_sha256']==sha(OUT/'head.py') and pre['history_sha256']==sha(OUT/'history.py')")
replace("len(selected['excluded_ids'])>=4808","len(selected['excluded_ids'])>=5008")
replace("read(run.PREVIOUS/'protocol.json')","read(run.ABC/'protocol.json')")
replace("r['decoded_prediction_sets']==26","r['decoded_prediction_sets']==38")
replace("keys=['base']+[f'{c}_{s}' for c in (*run.NAMES,'cnn') for s in run.SEEDS]", "all_configs=('A','B','C','D','E');keys=['base']+[f'{c}_{s}' for c in (*all_configs,'cnn') for s in run.SEEDS]")
replace("for c in (*run.NAMES,'cnn'):", "for c in (*all_configs,'cnn'):")
replace("key[0] in 'ABC'", "key[0] in 'ABCDE'")
replace("for c in run.NAMES:contrast_check(c+'_overlap','cnn_overlap',r['secondary_vs_cnn'][c],3)", "for c in all_configs:contrast_check(c+'_overlap','cnn_overlap',r['secondary_vs_cnn'][c],5)")
replace("contrast_check('C_overlap','A_overlap',r['exploratory_total_D'],1)", "for key,(a,b) in dict(neighbors=('C_overlap','B_overlap'),center=('B_overlap','A_overlap')).items():contrast_check(a,b,r['replication_abc'][key],2)\n    for c in all_configs:contrast_check(c+'_overlap',c+'_squared',r['exploratory_decoders'][c],5)")
replace("expected=dict(config='C',seed=min(run.SEEDS,key=lambda s:r['fits'][f'C_{s}']['development_nll']),decoder='overlap')", "config=min(run.NAMES,key=lambda c:np.mean([r['fits'][f'{c}_{s}']['development_nll'] for s in run.SEEDS]))\n    expected=dict(config=config,seed=min(run.SEEDS,key=lambda s:r['fits'][f'{config}_{s}']['development_nll']),decoder='overlap')")
replace("assert model.count_params()==info['parameters']==PARAMETERS", "assert model.count_params()==info['parameters']==PARAMETERS")
replace("=={'public_features','public_log_prior','frozen_probabilities'}", "=={'public_features','public_log_prior','frozen_probabilities','history_fractions','query_features'}")
replace("frozen_probabilities=tf.constant(f['base']))['count_probabilities']", "frozen_probabilities=tf.constant(f['base']),history_fractions=tf.constant(f['h']),query_features=tf.constant(f['q']))['count_probabilities']")
replace("for c in run.NAMES:\n        assert feature_mask(c).tolist()", "for c in run.NAMES:\n        assert feature_mask(c).tolist()")
# The frozen CNN has three original inputs, unlike the new five-input D/E exports.
replace("frozen_probabilities=tf.constant(cf['base']))['count_probabilities']", "frozen_probabilities=tf.constant(cf['base']))['count_probabilities']")
replace("trained_models=9,probability_sets=13,decoded_prediction_sets=26", "trained_models=6,frozen_abc_models=9,probability_sets=19,decoded_prediction_sets=38")
replace("A/B/C independent verification passed:", "D/E independent verification passed:")
replace("'positions, 9 models, 26 decoded prediction sets; violations=0'", "'positions, 6 new models, 38 decoded prediction sets; violations=0'")
marker="    require_baseline();assert run.quick.legacy.code_hashes()==read(run.quick.OLD/'protocol.json')['sources']"
extra="""    # Frozen A/B/C weights and their re-evaluated exports must remain identical.
    for c in ('A','B','C'):
        for seed in run.SEEDS:
            key=f'{c}_{seed}';directory=run.ABC/'models'/c/str(seed)
            assert sha(directory/'best.weights.h5')==selection['abc_weights'][key]
            fn=tf.saved_model.load(str(directory/'saved_model')).signatures['serving_default']
            p=fn(public_features=tf.constant(f['t']),public_log_prior=tf.constant(f['prior']),frozen_probabilities=tf.constant(f['base']))['count_probabilities'].numpy()
            with np.load(OUT/'predictions'/f'{key}.npz') as d:assert np.allclose(p,d['p'][:8],atol=1e-6)
    # Independently rebuild history categories from public events; hidden draws are irrelevant.
    from history import fractions,RIVER_INDICES
    manual=np.zeros((8,3,34,6),np.float32)
    for i,stream in enumerate(public['events']):
        for seat in range(1,4):
            discards=[e for e in stream if e[0]==seat and e[1]==3]
            if not discards:continue
            last=max(int(e[5]) for e in discards)
            for e in discards:
                age=last-int(e[5]);bucket=(0 if age<=2 else 1 if age<=5 else 2)*2+(int(e[3])&1)
                manual[i,seat-1,int(e[2])-1,bucket]+=1
    totals=manual.sum(-1,keepdims=True);manual=np.divide(manual,totals,out=np.full_like(manual,1/6),where=totals>0)
    for k in range(34):
        for j,offset in enumerate((-2,-1,0,1,2)):
            other=k+offset;valid=offset==0 or k<27 and 0<=other<27 and k//9==other//9
            expected_h=manual[:,:,other] if valid else np.full((8,3,6),1/6)
            assert np.allclose(f['h'][:,:,k,j],expected_h)
    changed=public['events'].copy();hidden=(changed[:,:,1]==2)&np.isin(changed[:,:,0],[1,2,3]);changed[:,:,2][hidden]=33;changed[:,:,3][hidden]=3
    assert np.array_equal(fractions(changed),f['h'])
    # D ignores nonconstant query fields; uniform history categories restore the C-form head.
    for c in run.NAMES:
        m=make_model(c,run.SEEDS[0]);m({k:tf.constant(v) for k,v in f.items()});m.load_weights(OUT/'models'/c/str(run.SEEDS[0])/'best.weights.h5')
        q=f['q'].copy();q[...,1:]+=.5
        a=m.attention(tf.constant(f['q'])).numpy();b=m.attention(tf.constant(q)).numpy()
        if c=='D':assert np.allclose(a,b)
        assert np.allclose(a.sum(-1),6,atol=1e-5) and np.all(a>0)
        sample={k:tf.constant(v) for k,v in f.items()};sample['h']=tf.fill(tf.shape(sample['h']),tf.constant(1/6,tf.float32))
        uniform=m(sample).numpy();m.history_kernel.assign(tf.zeros_like(m.history_kernel));assert np.allclose(uniform,m({k:tf.constant(v) for k,v in f.items()}).numpy(),atol=1e-6)
"""
replace(marker,extra+marker)
assert not (OUT/'verify.py').exists()
with (OUT/'verify.py').open('w',encoding='utf-8') as f:f.write(src);f.flush();os.fsync(f.fileno())
print('D/E independent verification source created')
