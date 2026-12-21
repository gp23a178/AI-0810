"""Whole-match paired uncertainty and transparent H/D/P result reporting."""
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
from prepare import OUT,ROOT,OLD,SEED,START,DEADLINE,read,save,sha,status,load_role,baseline_hashes

SEEDS=(2026122001,2026122002,2026122003)
BOOT=2000


def percentile(v,ends=(2.5,97.5)):
    v=np.asarray(v); v=v[np.isfinite(v)]
    return np.percentile(v,ends).tolist() if len(v) else None


def divide(a,b):
    a,b=np.broadcast_arrays(a,b)
    return np.divide(a,b,out=np.full(a.shape,np.nan,dtype=float),where=b!=0)


def ap_replicates(score,label,game,weights):
    """Weighted threshold AP, with ties grouped, for whole-game resampling."""
    score=np.asarray(score); y=np.asarray(label,float); game=np.asarray(game,int)
    order=np.argsort(-score,kind='stable'); s=score[order]; y=y[order]; g=game[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    values=[]
    for start in range(0,len(weights),32):
        mass=weights[start:start+32,g]
        tp=np.cumsum(mass*y[None,:],axis=1)[:,ends]
        total=np.cumsum(mass,axis=1)[:,ends]
        inc=np.diff(tp,axis=1,prepend=np.zeros((len(tp),1)))
        precision=divide(tp,total)
        values.append(divide(np.nansum(inc*precision,axis=1),tp[:,-1]))
    return np.concatenate(values)


def ap_summary(scores,label,game,weights):
    boot=np.mean([ap_replicates(s,label,game,weights) for s in scores],axis=0)
    seed_values=[float(ap_replicates(s,label,game,np.ones((1,weights.shape[1])))[0]) for s in scores]
    return dict(value=float(np.mean(seed_values)),ci95=percentile(boot),seed_values=seed_values),boot


def ratio_summary(numerators,denominator,weights):
    a=np.asarray(numerators,float)
    if a.ndim==1: a=a[None,:]
    b=np.asarray(denominator,float)
    if b.ndim==1: b=np.broadcast_to(b,a.shape)
    values=divide(a.sum(1),b.sum(1))
    draws=np.mean([divide(weights@aa,weights@bb) for aa,bb in zip(a,b)],axis=0)
    return dict(value=float(np.mean(values)),ci95=percentile(draws),seed_values=values.tolist()),draws


def game_sums(values,group,ng):
    return np.bincount(group,weights=values,minlength=ng)


def warnings(scores,truth,mask,groups,ng,threshold,weights):
    predicted=(scores>=threshold)&mask
    cells=[(predicted&truth).sum(1),(predicted&~truth).sum(1),
           ((~predicted)&truth&mask).sum(1),((~predicted)&(~truth)&mask).sum(1),
           predicted.any(1),np.ones(len(mask)),mask.sum(1)]
    rows=np.stack([game_sums(v,groups,ng) for v in cells],axis=1)
    sums=rows.sum(0); draws=weights@rows
    tp,fp,fn,tn,wp,np_,nc=sums
    def ratio(a,b,ia,ib):
        v=a/b if b else None
        return dict(value=float(v) if v is not None else None,ci95=percentile(divide(ia,ib)))
    out=dict(threshold=float(threshold),tp=int(tp),fp=int(fp),fn=int(fn),tn=int(tn),
        warnings=int(tp+fp),warning_positions=int(wp),positions=int(np_),candidates=int(nc),
        warning_games=int(np.sum(rows[:,0]+rows[:,1]>0)),positive_games=int(np.sum(rows[:,0]+rows[:,2]>0)),
        precision=ratio(tp,tp+fp,draws[:,0],draws[:,0]+draws[:,1]),
        recall=ratio(tp,tp+fn,draws[:,0],draws[:,0]+draws[:,2]),
        false_positive_rate=ratio(fp,fp+tn,draws[:,1],draws[:,1]+draws[:,3]),
        warning_position_fraction=ratio(wp,np_,draws[:,4],draws[:,5]),
        warning_candidate_fraction=ratio(tp+fp,nc,draws[:,0]+draws[:,1],draws[:,6]),
        counts_ci95={name:percentile(draws[:,i]) for i,name in enumerate(('tp','fp','fn','tn','warning_positions'))})
    out['target_point_pass']=bool(tp+fp>=100 and tp/(tp+fp)>=.8) if tp+fp else False
    out['target_lower_ci_pass']=bool(out['target_point_pass'] and out['precision']['ci95'] and out['precision']['ci95'][0]>=.8)
    return out


def regression_checks(weights):
    games=np.zeros(3,int); ones=np.ones((1,weights.shape[1]))
    assert abs(ap_replicates([.9,.8,.1],[1,0,1],games,ones)[0]-5/6)<1e-12
    assert abs(ap_replicates([.5,.5,.1],[1,0,1],games,ones)[0]-7/12)<1e-12
    assert abs(ap_replicates([.5,.5,.5],[1,0,1],games,ones)[0]-2/3)<1e-12
    assert np.all(np.isnan(ap_replicates([.5,.2,.1],[0,0,0],games,ones)))
    return dict(ap_ties=True,ap_zero_positive=True,paired_game_resampling=True)


def point_predictions(data,variant,seed,probabilities):
    from pifw_overlap_allocation import allocate_max_expected_overlap
    from mahjong.shanten import Shanten
    path=OUT/'predictions/final'/f'{variant}_point_{seed}.npz'
    if path.exists():
        with np.load(path) as d: return d['hands'],d['shanten']
    hands=[]; distances=[]; meld_indices=[68+71*s+68 for s in (1,2,3)]
    tick=time.monotonic()
    for i,p in enumerate(probabilities):
        h,_=allocate_max_expected_overlap(p,data['x'][i,-35:-1].astype(int),data['extra'][i,:3].astype(int))
        hands.append(h)
        distances.append([Shanten.calculate_shanten(tuple(row.tolist()),
              use_chiitoitsu=data['x'][i,meld_indices[j]]==0,
              use_kokushi=data['x'][i,meld_indices[j]]==0) for j,row in enumerate(h)])
    hands=np.asarray(hands,np.uint8); distances=np.asarray(distances,np.int16)
    assert np.array_equal(hands.sum(-1),data['extra'][:,:3])
    assert np.all(hands.sum(1)<=data['x'][:,-35:-1]) and np.all(hands<=4)
    with path.open('wb') as f:
        np.savez_compressed(f,hands=hands,shanten=distances); f.flush(); os.fsync(f.fileno())
    status('point_hands',variant=variant,seed=seed,seconds=time.monotonic()-tick)
    return hands,distances


def main():
    assert (OUT/'final_predictions_complete.json').exists()
    selection=read(OUT/'selection_frozen.json'); selections=selection['selections']
    assert sha(OUT/'training_complete.json')==selection['training_sha256']
    for p,h in selection['weights'].items(): assert sha(OUT/p)==h
    assert baseline_hashes()==read(OUT/'datasets.json')['baseline_hashes'], 'Production dependencies changed'
    data=load_role('final'); ng=50; group=data['game']; n=len(group)
    weights=np.random.default_rng(SEED+77).multinomial(ng,np.full(ng,1/ng),size=BOOT).astype(np.float32)
    checks=regression_checks(weights)
    ronmask=data['candidates'].astype(bool); rontruth=data['union'].astype(bool)
    legal_y=rontruth[ronmask]; legal_group=np.broadcast_to(group[:,None],ronmask.shape)[ronmask]
    riichi=data['x'][:,[68+71*s+69 for s in (1,2,3)]].astype(bool)
    nonriichi=~riichi; ready_y=(data['shanten']==0)[nonriichi]
    ready_group=np.broadcast_to(group[:,None],nonriichi.shape)[nonriichi]
    state_den=game_sums(np.ones(n),group,ng)
    hand_den=state_den*3; nonriichi_den=game_sums(nonriichi.sum(1),group,ng)
    candidate_den=game_sums(ronmask.sum(1),group,ng)
    report=dict(games=ng,positions=n,opponent_hands=n*3,nonriichi_opponent_hands=int(nonriichi.sum()),
         shape_tenpai_positives_nonriichi=int(ready_y.sum()),candidate_pairs=int(ronmask.sum()),
         legal_ron_positive_pairs=int(legal_y.sum()),mean_concealed_size=float(data['extra'][:,:3].mean()),
         primary_comparison='P-D',interval_method='paired whole-game bootstrap 2000; seed-average metrics, not probability ensemble',
         representative_seed=SEEDS[0],models={},primary_differences={},secondary_differences={},checks=checks,
         warning_threshold_source='development only; fixed before opening fresh final50',
         limitations=['50 final matches; seed-average uncertainty conditional on these three training seeds',
           'New-game evaluation, not unseen-player evaluation.',
           'H128 sampler uses marginal expectations and public-context hypothetical furiten; not exact posterior sampling.',
           'Current shape shanten/tenpai and legal ron only, not future turns or reduction in actual deal-ins.'])
    boots={}; ready_point_errors={}; warning_rows={}; all_perseed={}
    # Freeze the development constant prior as a probability-quality baseline.
    development=load_role('development'); dm=development['candidates'].astype(bool)
    prior=float(development['union'][dm].mean())
    report['constant_legal_ron_prior']=dict(development_probability=prior,
           final_prevalence=float(legal_y.mean()),constant_final_brier=float(np.mean((prior-legal_y)**2)))
    from evaluate import sigmoid,logit
    for variant in ('H','D','P'):
        progress_scores=[]; risk_scores=[]; hand_numerators=[]; hand_fraction_den=[]; hand_nll=[]
        progress_errors=[]; progress_exact=[]; brier=[]; brier_raw=[]; nll=[]; per_seed={}
        tenpai_brier=[]; point_ready_precision=[]
        for seed in SEEDS:
            with np.load(OUT/'predictions/final'/f'{variant}_{seed}.npz') as f: prediction={k:f[k] for k in f.files}
            if variant=='H':
                with np.load(OUT/'predictions/final'/f'H128_{seed}.npz') as f:
                    assert np.array_equal(f['indices'],np.arange(n))
                    ready=f['ready']; raw=f['union']
            else:
                ready=prediction['shanten_probabilities'][:,:,0]; raw=prediction['union_ron_probability']
            progress_scores.append(ready[nonriichi]); risk_scores.append(raw[ronmask])
            if variant in ('H','P'):
                h,hand_s=point_predictions(data,variant,seed,prediction['count_probabilities'])
                matches=np.minimum(h,data['y']).sum(-1)
                hand_numerators.append(game_sums(matches.sum(1),group,ng))
                hand_fraction_den.append(game_sums(data['y'].sum((1,2)),group,ng))
                lp=-np.log(np.maximum(np.take_along_axis(prediction['count_probabilities'],data['y'][...,None],axis=-1)[...,0],1e-12))
                hand_nll.append(game_sums(lp.sum((1,2)),group,ng))
            point_s=hand_s if variant=='H' else prediction['shanten_probabilities'].argmax(-1)
            errors=np.abs(point_s-data['shanten'])
            progress_errors.append(game_sums((errors*nonriichi).sum(1),group,ng))
            progress_exact.append(game_sums(((point_s==data['shanten'])*nonriichi).sum(1),group,ng))
            tenpai_brier.append(game_sums((((ready-(data['shanten']==0))**2)*nonriichi).sum(1),group,ng))
            calibration=selections[f'{variant}_{seed}_full']
            q=sigmoid(calibration['platt'][0]*logit(raw)+calibration['platt'][1])
            brier.append(game_sums((((q-rontruth)**2)*ronmask).sum(1),group,ng))
            brier_raw.append(game_sums((((raw-rontruth)**2)*ronmask).sum(1),group,ng))
            losses=-(rontruth*np.log(np.maximum(q,1e-12))+(1-rontruth)*np.log(np.maximum(1-q,1e-12)))
            nll.append(game_sums((losses*ronmask).sum(1),group,ng))
            policies={}
            for budget,t in calibration['fpr_thresholds'].items():
                policies[f'fpr_{budget}']=warnings(q,rontruth,ronmask,group,ng,t,weights)
            policies['precision_goal']=warnings(q,rontruth,ronmask,group,ng,calibration['goal']['threshold'],weights)
            policies['precision_goal']['development_selection']=calibration['goal']
            per_seed[str(seed)]=dict(warnings=policies)
        out={}
        out['tenpai_AP'],boots[(variant,'tenpai_AP')]=ap_summary(progress_scores,ready_y,ready_group,weights)
        out['legal_ron_AP'],boots[(variant,'legal_ron_AP')]=ap_summary(risk_scores,legal_y,legal_group,weights)
        out['shanten_MAE_nonriichi'],boots[(variant,'shanten_MAE_nonriichi')]=ratio_summary(progress_errors,nonriichi_den,weights)
        out['shanten_exact_nonriichi'],boots[(variant,'shanten_exact_nonriichi')]=ratio_summary(progress_exact,nonriichi_den,weights)
        out['tenpai_Brier_nonriichi'],boots[(variant,'tenpai_Brier_nonriichi')]=ratio_summary(tenpai_brier,nonriichi_den,weights)
        for metric,values in [('legal_ron_Brier',brier),('legal_ron_Brier_raw',brier_raw),('legal_ron_NLL',nll)]:
            out[metric],boots[(variant,metric)]=ratio_summary(values,candidate_den,weights)
        if variant in ('H','P'):
            out['hand_matches'],boots[(variant,'hand_matches')]=ratio_summary(hand_numerators,hand_den,weights)
            out['hand_match_fraction'],_=ratio_summary(hand_numerators,hand_fraction_den,weights)
            out['hand_NLL'],_=ratio_summary(hand_nll,hand_den*34,weights)
        out['representative_warning_policies']=per_seed[str(SEEDS[0])]['warnings']
        out['all_seed_warning_policies']=per_seed
        report['models'][variant]=out
        status('statistics',variant=variant,tenpai_AP=out['tenpai_AP']['value'],legal_ron_AP=out['legal_ron_AP']['value'])
    for metric in ('tenpai_AP','legal_ron_AP'):
        delta=boots[('P',metric)]-boots[('D',metric)]
        point=report['models']['P'][metric]['value']-report['models']['D'][metric]['value']
        ci=percentile(delta,(1.25,98.75))
        report['primary_differences'][metric]=dict(value=point,ci95=percentile(delta),simultaneous_ci95=ci,
              confirmed_improvement=bool(ci and ci[0]>0))
    for metric in ('shanten_MAE_nonriichi','legal_ron_Brier','legal_ron_Brier_raw','legal_ron_NLL'):
        delta=boots[('P',metric)]-boots[('D',metric)]
        report['secondary_differences'][metric]=dict(value=report['models']['P'][metric]['value']-report['models']['D'][metric]['value'],ci95=percentile(delta),exploratory=True)
    hand_delta=boots[('P','hand_matches')]-boots[('H','hand_matches')]
    report['secondary_differences']['P_minus_H_hand_matches']=dict(value=report['models']['P']['hand_matches']['value']-report['models']['H']['hand_matches']['value'],ci95=percentile(hand_delta),exploratory=True)
    # Representative frozen 1% warning policy: paired recall and false-alarm differences.
    for metric in ('precision','recall','false_positive_rate','warning_position_fraction'):
        # Recover each per-game ratio directly rather than comparing separate CIs.
        arrays=[]
        for variant in ('D','P'):
            with np.load(OUT/'predictions/final'/f'{variant}_{SEEDS[0]}.npz') as f: raw=f['union_ron_probability']
            cal=selections[f'{variant}_{SEEDS[0]}_full']; q=sigmoid(cal['platt'][0]*logit(raw)+cal['platt'][1])
            pred=(q>=cal['fpr_thresholds']['0.01'])&ronmask
            tp=game_sums((pred&rontruth).sum(1),group,ng); fp=game_sums((pred&~rontruth).sum(1),group,ng)
            pos=game_sums((rontruth&ronmask).sum(1),group,ng); neg=candidate_den-pos
            if metric=='precision': a,b=tp,tp+fp
            elif metric=='recall': a,b=tp,pos
            elif metric=='false_positive_rate': a,b=fp,neg
            else: a,b=game_sums(pred.any(1),group,ng),state_den
            arrays.append((float(a.sum()/b.sum()) if b.sum() else None,divide(weights@a,weights@b)))
        report['secondary_differences']['warning_'+metric]=dict(value=arrays[1][0]-arrays[0][0] if all(x[0] is not None for x in arrays) else None,
              ci95=percentile(arrays[1][1]-arrays[0][1]),representative_seed=SEEDS[0],exploratory=True)
    report['production_hashes_unchanged']=True
    report['time_at_analysis_seconds']=time.time()-START
    save(OUT/'results.json',report)
    status('statistics_complete',elapsed_seconds_at_report=report['time_at_analysis_seconds'])


if __name__=='__main__': main()
