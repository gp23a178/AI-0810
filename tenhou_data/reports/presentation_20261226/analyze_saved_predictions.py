"""Post-hoc reporting analysis of already-opened tests; no fit or threshold selection."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np
from mahjong.shanten import Shanten

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'tenhou_data/experiments/quick_random_rank_20261217'


@lru_cache(maxsize=200000)
def distance(counts, special):
    return int(Shanten.calculate_shanten(counts, use_chiitoitsu=special, use_kokushi=special))


def main():
    started = time.monotonic()
    with np.load(SOURCE / 'test_scoring.npz') as z:
        y = z['y'].astype(int)
        closed = ~z['opened']
        groups = z['game']
    truth = np.asarray([[distance(tuple(hand), bool(closed[i,j])) for j,hand in enumerate(row)] for i,row in enumerate(y)])
    # The test is already opened. These are exploratory added endpoints, not a
    # new held-out confirmation or a basis for choosing a display threshold.
    w = np.random.default_rng(2026122601).multinomial(100, [0.01]*100, 10000)

    def estimate(a,b):
        if b.sum() == 0:
            return {'value':None,'ci95':[None,None]}
        den = w @ b
        boot = np.divide(w@a, den, out=np.full(len(w), np.nan), where=den>0)
        return dict(value=float(a.sum()/b.sum()),ci95=np.nanpercentile(boot,[2.5,97.5]).tolist())

    models, group_metrics, dependencies = {}, {}, {}
    for config, decoder in [('A','squared'),('A','overlap'),('C','squared'),('C','overlap')]:
        stats, seeds = [], []
        for seed in (2026121701,2026121702,2026121703):
            scored = SOURCE / 'predictions' / f'{config}_{seed}_scored.npz'
            prob = SOURCE / 'predictions' / f'{config}_{seed}.npz'
            for p in (scored, prob):
                dependencies[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(scored) as z:
                h = z['hands_'+decoder].astype(int)
            with np.load(prob) as z:
                mean = (z['p']*np.arange(5)).sum(-1)
            predicted = np.asarray([[distance(tuple(hand), bool(closed[i,j])) for j,hand in enumerate(row)] for i,row in enumerate(h)])
            actual_ready = truth == 0
            guessed_ready = predicted == 0
            row = np.zeros((100,15),float)
            for gi in range(100):
                use = groups==gi
                tp=np.sum(actual_ready[use]&guessed_ready[use]);fp=np.sum(~actual_ready[use]&guessed_ready[use]);fn=np.sum(actual_ready[use]&~guessed_ready[use]);tn=np.sum(~actual_ready[use]&~guessed_ready[use])
                row[gi]=[np.minimum(h[use],y[use]).sum(),y[use].sum(),np.abs(h[use]-y[use]).sum(),np.square(h[use]-y[use]).sum(),np.abs(mean[use]-y[use]).sum(),np.square(mean[use]-y[use]).sum(),np.abs(predicted[use]-truth[use]).sum(),(predicted[use]==truth[use]).sum(),tp,fp,fn,tn,use.sum()*3,use.sum()*102,(h[use]==y[use]).all(-1).sum()]
            stats.append(row)
            seeds.append(dict(seed=seed,tp=int(row[:,8].sum()),fp=int(row[:,9].sum()),fn=int(row[:,10].sum()),tn=int(row[:,11].sum())))
        a=np.mean(stats,axis=0)
        key=config+'_'+decoder
        group_metrics[key]=a
        models[key]=dict(match_count=estimate(a[:,0],a[:,12]),match_fraction=estimate(a[:,0],a[:,1]),integer_mae=estimate(a[:,2],a[:,13]),integer_mse=estimate(a[:,3],a[:,13]),soft_mae=estimate(a[:,4],a[:,13]),soft_mse=estimate(a[:,5],a[:,13]),shanten_mae=estimate(a[:,6],a[:,12]),shanten_exact=estimate(a[:,7],a[:,12]),shape_tenpai_precision=estimate(a[:,8],a[:,8]+a[:,9]),shape_tenpai_recall=estimate(a[:,8],a[:,8]+a[:,10]),shape_tenpai_tp_mean=float(a[:,8].sum()),shape_tenpai_fp_mean=float(a[:,9].sum()),shape_tenpai_fn_mean=float(a[:,10].sum()),shape_tenpai_tn_mean=float(a[:,11].sum()),per_seed=seeds,whole_hand_exact=estimate(a[:,14],a[:,12]))
    a,b=group_metrics['C_overlap'],group_metrics['A_squared']
    differences={}
    for name,col in [('shanten_mae',6),('shanten_exact',7)]:
        d=a[:,col]-b[:,col]
        boot=(w@d)/(w@a[:,12])
        differences[name]=dict(value=float(d.sum()/a[:,12].sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist())
    secondary_contrasts={}
    for contrast,left,right in [('package','C_overlap','A_squared'),('local_features','C_overlap','A_overlap'),('allocation','C_overlap','C_squared')]:
        a,b=group_metrics[left],group_metrics[right]
        metrics={}
        for name,num,den in [('shanten_mae',6,(12,)),('shanten_exact',7,(12,)),('shape_tenpai_precision',8,(8,9)),('shape_tenpai_recall',8,(8,10))]:
            da=a[:,list(den)].sum(-1);db=b[:,list(den)].sum(-1)
            ba=(w@a[:,num])/(w@da);bb=(w@b[:,num])/(w@db)
            metrics[name]=dict(value=float(a[:,num].sum()/da.sum()-b[:,num].sum()/db.sum()),ci95=np.nanpercentile(ba-bb,[2.5,97.5]).tolist())
        secondary_contrasts[contrast]=dict(comparison=[left,right],metrics=metrics,interpretation='exploratory multiple endpoints; no confirmatory familywise claim')
    actual=[0,1,2,9,10,11,18,19,20,27,27,31,31]
    predicted=actual[:-1]+[32]
    def counts(tiles):
        return tuple(Counter(tiles)[i] for i in range(34))
    ca,cp=counts(actual),counts(predicted)
    example=dict(synthetic=True,actual='123萬 123筒 123索 東東 白白',predicted='123萬 123筒 123索 東東 白發',actual_size=sum(ca),predicted_size=sum(cp),matching_tiles=sum(min(x,y) for x,y in zip(ca,cp)),actual_shanten=distance(ca,True),predicted_shanten=distance(cp,True))
    assert example['matching_tiles']==12 and example['actual_shanten']==0 and example['predicted_shanten']==1
    obj=dict(analysis_type='post_hoc_exploratory_on_already_opened_100_games',new_training=False,new_final_evaluation=False,games=100,positions=len(y),opponent_hands=y.shape[0]*3,mean_concealed_size=float(y.sum()/len(y)/3),shape_tenpai_true_count=int((truth==0).sum()),shape_tenpai_definition='concealed hand structure has shanten0; yaku/furiten/ron legality are NOT evaluated by this endpoint',intervals='whole-game paired bootstrap10000, score means over3 seeds, sparse endpoints have limited support',models=models,differences=differences,secondary_contrasts=secondary_contrasts,explanation_example=example,source_hashes=dependencies,seconds=time.monotonic()-started)
    p=OUT/'追加分析.json'
    with p.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    print(json.dumps({k:v for k,v in obj.items() if k not in ('source_hashes','models')},ensure_ascii=False),flush=True)
    print('MODELS',json.dumps(models,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
