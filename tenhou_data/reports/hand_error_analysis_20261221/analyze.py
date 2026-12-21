"""Exploratory analysis of already opened holdouts; no training or inference."""
from pathlib import Path
import numpy as np,json,hashlib,os,time
ROOT=Path('/home/p-user/WSL/AI-0810');EXP=ROOT/'tenhou_data/experiments';OUT=ROOT/'tenhou_data/reports/hand_error_analysis_20261221';OUT.mkdir(exist_ok=True)
data=[];probs=[];games=[];ids=set();source_hashes={}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ('quick_local_global100_20261220','quick_shape_aux100_20261220','quick_beam_decode_20261220'):
    directory=EXP/name;split=json.loads((directory/'datasets.json').read_text())
    with np.load(directory/'final_public.npz') as z: y=z['y'].astype(int);x=z['x'];extra=z['extra'];group=z['game']
    if name!='quick_beam_decode_20261220':
        path=directory/'predictions/previous_cnn_2026121302.npz'
        with np.load(path) as z:h=z['hands'].astype(int);p=z['p'];strata=z['stratum_metrics']
        probs.append((y,h,p,group+len(games)))
        source_hashes[str(path.relative_to(ROOT))]=digest(path)
    else:
        hs=[];ss=[]
        for gi,g in enumerate(split['final']):
            path=directory/'predictions'/(g['game_id']+'.npz')
            with np.load(path) as z:hs.append(z['cnn_reference_hands']);ss.append(z['cnn_reference_strata'])
            source_hashes[str(path.relative_to(ROOT))]=digest(path)
        h=np.concatenate(hs).astype(int);strata=np.asarray(ss)
    assert np.array_equal(h.sum(-1),extra[:,:3])
    assert np.all(h.sum(1)<=x[:,-35:-1])
    for gi,g in enumerate(split['final']):
        assert g['game_id'] not in ids;ids.add(g['game_id']);use=group==gi
        games.append(dict(game_id=g['game_id'],cohort=name,positions=int(use.sum())))
    data.append((y,h,x,extra,group,strata))
Y=np.concatenate([d[0] for d in data]);H=np.concatenate([d[1] for d in data]);G=np.concatenate([d[4]+50*i for i,d in enumerate(data)])
X=np.concatenate([d[2] for d in data])
cm=np.zeros((5,5),np.int64);np.add.at(cm,(Y.reshape(-1),H.reshape(-1)),1)
pergame=[]
def counts(y,h):
    missing=np.maximum(y-h,0);surplus=np.maximum(h-y,0)
    vals=[min(y.shape[0],999999)*3,np.minimum(y,h).sum(),y.sum(),missing.sum(),(surplus*(y==0)).sum(),surplus.sum(),((y>0)&(h==0)).sum(),np.sum(y>0),np.sum(h>0),np.all(y==h,axis=-1).sum()]
    vals += [((y>=k)&(h<k)).sum() for k in (1,2,3,4)]
    vals += [(missing*(y==k)).sum() for k in range(1,5)]
    vals += [((y==k)&(h==k)).sum() for k in range(5)]
    vals += [(y==k).sum() for k in range(5)]
    vals += [(h==k).sum() for k in range(5)]
    return np.asarray(vals,float)
for gi in range(150):pergame.append(counts(Y[G==gi],H[G==gi]))
a=np.asarray(pergame);w=np.random.default_rng(2026122109).multinomial(150,np.full(150,1/150),size=10000).astype(float)
def ratio(num,den):
    if np.sum(den)==0:return dict(value=None,ci95=[None,None])
    ns=w@num;ds=w@den;boot=np.divide(ns,ds,out=np.full(len(w),np.nan),where=ds>0)
    return dict(value=float(np.sum(num)/np.sum(den)),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())
summary=dict(games=150,positions=len(Y),hands=len(Y)*3,matches=ratio(a[:,1],a[:,0]),match_fraction=ratio(a[:,1],a[:,2]),true_distinct_kinds_per_hand=ratio(a[:,7],a[:,0]),predicted_distinct_kinds_per_hand=ratio(a[:,8],a[:,0]),missed_copies=int(a[:,3].sum()),surplus_copies=int(a[:,5].sum()),surplus_on_absent_kind=ratio(a[:,4],a[:,5]),missed_copy_thresholds={str(k):dict(count=int(a[:,9+k].sum()),fraction_of_missing=ratio(a[:,9+k],a[:,3])) for k in (1,2,3,4)},missing_by_true_kind_count={str(k):dict(count=int(a[:,13+k].sum()),fraction_of_missing=ratio(a[:,13+k],a[:,3])) for k in range(1,5)},true_to_pred_count_confusion=cm.tolist(),true_count_histogram=cm.sum(1).tolist(),prediction_count_histogram=cm.sum(0).tolist(),exact_count_recall={str(k):ratio(a[:,18+k],a[:,23+k]) for k in range(5)},complete_hand_correct=int(a[:,9].sum()))
# Distribution analysis on 100 games for which fixed-CNN probabilities were saved.
py=np.concatenate([d[0] for d in probs]);ph=np.concatenate([d[1] for d in probs]);pp=np.concatenate([d[2] for d in probs]);pg=np.concatenate([d[3] for d in probs])
tails=np.flip(np.cumsum(np.flip(pp[...,1:],-1),-1),-1)
calibration={}
for k in range(1,5):
    q=tails[...,k-1];truth=py>=k;selected=ph>=k
    bins=[]
    for lo,hi in zip([0,.05,.1,.2,.4,.6,.8],[.05,.1,.2,.4,.6,.8,1.000001]):
        use=(q>=lo)&(q<hi)
        if use.sum():bins.append(dict(lo=lo,hi=min(hi,1),n=int(use.sum()),mean_probability=float(q[use].mean()),actual_rate=float(truth[use].mean())))
    calibration[str(k)]=dict(observed=int(truth.sum()),expected=float(q.sum()),selected=int(selected.sum()),selected_hits=int((truth&selected).sum()),brier=float(((q-truth)**2).mean()),probability_on_true_positive=float(q[truth].mean()),bins=bins)
# Mean probability assigned to each true count vs empirical prevalence; does not condition on labels at inference.
mean_distribution=pp.mean((0,1,2)).tolist();actual_distribution=(np.bincount(py.reshape(-1),minlength=5)/py.size).tolist()
# Comparable correction mistakes: gain of adding true missed copy vs removing selected surplus.
copy_comparisons=[]
for n in range(len(py)):
    for seat in range(3):
        miss=[];extra=[]
        for t in range(34):
            for k in range(ph[n,seat,t]+1,py[n,seat,t]+1):miss.append(float(tails[n,seat,t,k-1]))
            for k in range(py[n,seat,t]+1,ph[n,seat,t]+1):extra.append(float(tails[n,seat,t,k-1]))
        if miss:
            copy_comparisons.append([np.mean(miss),np.mean(extra),max(miss)-min(extra),len(miss)])
copy_comparisons=np.asarray(copy_comparisons)
# Decompose confusion by broad kind without invoking a model.
types={}
for key,use in [('numbered',np.arange(34)<27),('honor',np.arange(34)>=27),('terminal',np.isin(np.arange(34),[0,8,9,17,18,26])),('middle_rank',np.isin(np.arange(34)%9,[3,4,5])&(np.arange(34)<27))]:
    yy=Y[:,:,use];hh=H[:,:,use]
    types[key]=dict(true_copies=int(yy.sum()),matched_copies=int(np.minimum(yy,hh).sum()),predicted_copies=int(hh.sum()),true_copy_recovery=float(np.minimum(yy,hh).sum()/max(yy.sum(),1)))
stratum_names=('no_discards','early1_5','middle6_10','late11_plus','closed','open','riichi','not_riichi')
st=np.concatenate([d[5] for d in data]);strata={name:dict(hands=int(st[:,i,1].sum()),matches=ratio(st[:,i,0],st[:,i,1]),match_fraction=ratio(st[:,i,0],st[:,i,2])) for i,name in enumerate(stratum_names)}
result=dict(description='Exploratory error audit of same fixed CNN seed2026121302 on three previously opened disjoint holdouts; not new final evaluation',summary=summary,probability_audit=dict(games=100,hands=len(py)*3,tail_calibration=calibration,mean_prediction_distribution=mean_distribution,actual_count_distribution=actual_distribution,wrong_copy_vs_missed_copy=dict(hands_with_errors=len(copy_comparisons),mean_probability_missed=float(copy_comparisons[:,0].mean()),mean_probability_surplus=float(copy_comparisons[:,1].mean()),hands_with_nonnegative_best_swap=int((copy_comparisons[:,2]>=0).sum()),note='diagnostic comparison uses truth only after predictions; cannot directly reveal a legal beneficial exchange due to cross-player supply constraints')),kind_groups=types,strata=strata,games=games,source_hashes=source_hashes,uncertainty='10000 whole-game bootstrap, exploratory, fixed model, no multiple-comparison claims',no_training=True,no_new_inference=True,proposal_stage=True)
p=OUT/'analysis.json'
with p.open('w',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
np.savez_compressed(OUT/'per_game_counts.npz',counts=a)
os.sync()
print(json.dumps(dict(summary=summary,calibration={k:{x:v[x] for x in ('observed','expected','selected','selected_hits','probability_on_true_positive')} for k,v in calibration.items()},kind_groups=types,strata=strata,copy_comparison=result['probability_audit']['wrong_copy_vs_missed_copy']),ensure_ascii=False))
