"""Prespecified descriptive progress/ron strata; no model selection."""
import sys
import numpy as np
from prepare import OUT,SEED,read,save,load_role,status
sys.path.insert(0,str(OUT))
from report import ap_summary,ratio_summary,game_sums


def main():
    a=load_role('final'); n=len(a['x']); ng=50; group=a['game']
    turns=np.zeros((n,3),int); own_turn=np.zeros(n,int); offset=0
    for g in read(OUT/'datasets.json')['final']:
        rows=read(OUT/'sidecars/final'/(g['game_id']+'.json'))
        for j,row in rows.items():
            req=row['request']; obs=req['observation']; viewer=obs['observer']; i=offset+int(j)
            turns[i]=[len(req['public_context']['discard_history'][(viewer+k)%4]) for k in (1,2,3)]
            own_turn[i]=1+len(req['public_context']['discard_history'][viewer])
        offset+=read(OUT/'data/final'/(g['game_id']+'.json'))['positions']
    melds=a['x'][:,[68+71*s+68 for s in (1,2,3)]]
    riichi=a['x'][:,[68+71*s+69 for s in (1,2,3)]].astype(bool)
    progressive={'early_0_5':turns<=5,'middle_6_10':(turns>=6)&(turns<=10),'late_11plus':turns>=11,
                 'closed':melds==0,'open':melds>0}
    risk={'early_1_5':own_turn<=5,'middle_6_10':(own_turn>=6)&(own_turn<=10),'late_11plus':own_turn>=11,
          'no_opponent_riichi':~riichi.any(1),'some_opponent_riichi':riichi.any(1),
          'no_opponent_meld':~(melds>0).any(1),'some_opponent_meld':(melds>0).any(1)}
    w=np.random.default_rng(SEED+88).multinomial(ng,np.full(ng,1/ng),size=1000).astype(np.float32)
    out=dict(progress_turn_definition='opponent public discard count before current decision; non-riichi only',
             risk_turn_definition='observer public discard count plus one, including call discards',
             all_strata_exploratory=True,bootstrap_unit='whole match,1000 repetitions',progress={},risk={})
    pred={}
    for v in ('H','D','P'):
        ps=[];rs=[];es=[];hs=[]
        for seed in (2026122001,2026122002,2026122003):
            with np.load(OUT/'predictions/final'/f'{v}_{seed}.npz') as d:
                if v=='H':
                    with np.load(OUT/'predictions/final'/f'H128_{seed}.npz') as f:
                        ps.append(f['ready']);rs.append(f['union'])
                    with np.load(OUT/'predictions/final'/f'H_point_{seed}.npz') as f: s=f['shanten']
                else:
                    ps.append(d['shanten_probabilities'][:,:,0]);rs.append(d['union_ron_probability']);s=d['shanten_probabilities'].argmax(-1)
                es.append(np.abs(s-a['shanten']))
            if v in ('H','P'):
                with np.load(OUT/'predictions/final'/f'{v}_point_{seed}.npz') as f:
                    hs.append(np.minimum(f['hands'],a['y']).sum(-1))
        pred[v]=(ps,rs,es,hs)
    for name,mask in progressive.items():
        mask=mask&~riichi; y=(a['shanten']==0)[mask]; groups=np.broadcast_to(group[:,None],mask.shape)[mask]
        d=dict(opponent_hands=int(mask.sum()),positives=int(y.sum()),games=int(len(np.unique(groups))),models={})
        for v,(ps,rs,es,hs) in pred.items():
            m={}
            m['tenpai_AP'],_=ap_summary([x[mask] for x in ps],y,groups,w)
            den=game_sums(mask.sum(1),group,ng)
            m['shanten_MAE'],_=ratio_summary([game_sums((x*mask).sum(1),group,ng) for x in es],den,w)
            if hs:
                m['hand_matches'],_=ratio_summary([game_sums((x*mask).sum(1),group,ng) for x in hs],den,w)
                size=game_sums((a['extra'][:,:3]*mask).sum(1),group,ng)
                m['hand_match_fraction'],_=ratio_summary([game_sums((x*mask).sum(1),group,ng) for x in hs],size,w)
            d['models'][v]=m
        out['progress'][name]=d
    for name,states in risk.items():
        mask=a['candidates'].astype(bool)&states[:,None]; y=a['union'][mask]
        groups=np.broadcast_to(group[:,None],mask.shape)[mask]
        d=dict(positions=int(states.sum()),candidates=int(mask.sum()),positives=int(y.sum()),games=int(len(np.unique(groups))),models={})
        for v,(ps,rs,es,hs) in pred.items():
            metric,_=ap_summary([x[mask] for x in rs],y,groups,w)
            d['models'][v]=dict(legal_ron_AP=metric)
        out['risk'][name]=d
    save(OUT/'strata.json',out)
    status('strata_complete')


if __name__=='__main__': main()
