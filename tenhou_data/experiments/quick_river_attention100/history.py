"""Public discard-category fractions for reweighting the same five C river counts."""
import numpy as np
OFFSETS=np.array([-2,-1,0,1,2])
RIVER_INDICES=np.array([52,53,73,54,55])
QUERY_NAMES=['constant','base_expected_count_div4','base_presence','number_rank_div9','honor','terminal','riichi','meld_count_div4']

def fractions(events):
    n=len(events);counts=np.zeros((n,3,34,6),np.float32)
    for i,stream in enumerate(events):
        for seat in (1,2,3):
            e=stream[(stream[:,0]==seat)&(stream[:,1]==3)]
            if len(e)==0:continue
            assert np.all((e[:,2]>=1)&(e[:,2]<=34))
            turn=e[:,5].astype(int);age=turn.max()-turn
            bucket=np.where(age<=2,0,np.where(age<=5,1,2))*2+(e[:,3]&1)
            np.add.at(counts[i,seat-1],(e[:,2].astype(int)-1,bucket),1.)
    total=counts.sum(-1,keepdims=True)
    props=np.divide(counts,total,out=np.full_like(counts,1/6),where=total>0)
    kinds=np.arange(34)[:,None];near=kinds+OFFSETS
    valid=(near==kinds)|((kinds<27)&(near>=0)&(near<27)&(near//9==kinds//9))
    h=props[:,:,np.clip(near,0,33)]
    h=np.where(valid[None,None,:,:,None],h,np.float32(1/6)).astype(np.float32)
    assert h.shape==(n,3,34,5,6) and np.allclose(h.sum(-1),1)
    return h

def query_features(f):
    base=f['base'];t=f['t'];k=np.arange(34)[None,None,:];number=k<27
    def field(v):return np.broadcast_to(v,base.shape[:-1])
    q=np.stack([np.ones(base.shape[:-1]),(base*np.arange(5)).sum(-1)/4,1-base[...,0],
        field(((k%9+1)/9)*number),field(~number),field(number&((k%9==0)|(k%9==8))),t[...,12],t[...,13]],-1).astype(np.float32)
    assert q.shape==(*base.shape[:-1],8) and np.isfinite(q).all()
    return q
