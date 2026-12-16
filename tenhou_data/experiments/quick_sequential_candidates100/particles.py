"""Causal public-event particle proposals, never using opponents' private draw kinds."""
from collections import Counter
import hashlib
import numpy as np

PARTICLES=128
RED={35:5,36:14,37:23}

def kind(tile):return RED.get(abs(int(tile)),abs(int(tile)))-1

def sanitize(row,meld=None):
    action=int(row['action']);actor=int(row['actor'])
    event=dict(state_index=int(row['state_index']),action=action,actor=actor)
    if action==0:
        # Only the observer's initial private tiles are accepted by the caller.
        event['dora']=kind(row['dora_1'])
    elif action==1:
        # This field is removed for opponent draws in public_stream().
        event['tile']=kind(row['target_tile'])
    elif action==2:
        event.update(tile=kind(row['target_tile']),tsumogiri=bool(row['tsumogiri']))
    elif action==3:
        name,tiles,called,source=meld
        consumed=[called] if name=='kakan' else tiles if name=='ankan' else [t for t in tiles if t!=called]
        counts=np.bincount([t//4 for t in consumed],minlength=34).astype(np.int16)
        event.update(meld_type=name,consumed=counts)
    elif action==5:event['tile']=kind(row['target_tile'])
    return event

def public_stream(root,observer):
    import paifu_csv_henkan as converter
    calls=iter(e for e in root if e.tag=='N')
    for row in converter.snapshots(root,reference=True):
        meld=converter.decode_meld(int(next(calls).attrib['m']),int(row['actor'])) if row['action']==3 else None
        event=sanitize(row,meld)
        if event['action']==0:
            own=np.zeros(34,np.int16)
            for t in range(1,38):own[kind(t)]+=int(row[f'p{observer}_hand_{t}'])
            event['own_initial']=own
        if event['action']==1 and event['actor']!=observer:event['tile']=-1
        yield event

def draw_rows(pool,rng,relative=None):
    pool=np.maximum(pool,0)
    weights=pool.astype(np.float64)
    if relative is not None:weights*=relative
    total=weights.sum(-1);empty=total<=0
    if np.any(empty):weights[empty]=pool[empty];total=weights.sum(-1)
    assert np.all(total>0),'No unseen tile for a hypothesized draw'
    u=rng.random(len(pool))*total
    return np.minimum((np.cumsum(weights,axis=1)<=u[:,None]).sum(1),33)

def sample_worlds(remaining,sizes,rng,n=PARTICLES,guide=None):
    remaining=np.asarray(remaining,np.int16);sizes=np.asarray(sizes,int)
    assert np.all(remaining>=0) and sizes.sum()<=remaining.sum()
    pool=np.broadcast_to(remaining,(n,34)).copy();hands=np.zeros((n,3,34),np.int16);rows=np.arange(n)
    # Randomizing seat order avoids systematically assigning the scarce tiles to seat 1 first.
    for seat in rng.permutation(3):
        density=None if guide is None else np.maximum((guide[seat]*np.arange(5)).sum(-1)/np.maximum(remaining,1),.03)
        for _ in range(sizes[seat]):
            chosen=draw_rows(pool,rng,density);hands[rows,seat,chosen]+=1;pool[rows,chosen]-=1
    return hands

class Filter:
    def __init__(self,observer,seed):
        self.observer=observer;self.seats=[(observer+j)%4 for j in (1,2,3)];self.rng=np.random.default_rng(seed)
        self.stats=Counter();self.guide=None;self.hands=None
    def reset(self,event):
        self.remaining=np.full(34,4,np.int16)-event['own_initial'];self.remaining[event['dora']]-=1
        self.sizes=np.full(3,13,np.int16);self.pending=np.zeros(3,bool);self.guide=None
        self.hands=sample_worlds(self.remaining,self.sizes,self.rng);self.weights=np.full(PARTICLES,1/PARTICLES)
        self.stats['rounds']+=1
    def effective_sizes(self):return self.sizes-self.pending.astype(np.int16)
    def replenish(self,n):return sample_worlds(self.remaining,self.effective_sizes(),self.rng,n,self.guide)
    def normalize(self):
        valid=(self.hands>=0).all((1,2))&(self.hands<=4).all((1,2))
        valid&=(self.hands.sum(1)<=self.remaining).all(1)
        valid&=(self.hands.sum(-1)==self.effective_sizes()).all(1)
        self.weights=np.where(valid,self.weights,0.)
        total=self.weights.sum()
        if not np.isfinite(total) or total<=0:
            self.hands=self.replenish(PARTICLES);self.weights.fill(1/PARTICLES);self.stats['full_resets']+=1;return
        self.weights/=total;ess=1/np.square(self.weights).sum();self.stats['ess_sum']+=ess;self.stats['ess_events']+=1
        if ess<PARTICLES/2:
            ix=self.rng.choice(PARTICLES,PARTICLES,replace=True,p=self.weights);self.hands=self.hands[ix].copy()
            self.hands[-16:]=self.replenish(16);self.weights.fill(1/PARTICLES)
            self.stats['resamples']+=1;self.stats['refreshed_particles']+=16
    def pool(self):return self.remaining-self.hands.sum(1)
    def unknown_draw(self,seat,required=None):
        pool=self.pool();positive=np.maximum(pool,0);rows=np.arange(PARTICLES)
        if required is None:
            empty=positive.sum(1)<=0;self.weights[empty]=0
            if np.any(empty):positive[empty,0]=1
            drawn=draw_rows(positive,self.rng)
        else:
            shortage=np.maximum(required-self.hands[:,seat],0);missing=shortage.sum(1)
            valid=missing<=1;forced=np.argmax(shortage,1);any_draw=missing==0
            probability=np.where(any_draw,1.,positive[rows,forced]/np.maximum(positive.sum(1),1))
            self.weights*=np.where(valid,probability,0.)
            empty=positive.sum(1)<=0;self.weights[empty]=0
            if np.any(empty):positive[empty,0]=1
            drawn=draw_rows(positive,self.rng);drawn=np.where(any_draw,drawn,forced)
        self.hands[rows,seat,drawn]+=1
    def update(self,event):
        action,actor=event['action'],event['actor'];self.stats['public_events']+=1
        if action==0:self.reset(event);return
        seat=self.seats.index(actor) if actor in self.seats else None
        if action==1:
            if seat is None:
                tile=event['tile'];pool=self.pool();self.weights*=np.maximum(pool[:,tile],0)/np.maximum(pool.sum(1),1)
                self.remaining[tile]-=1;self.normalize();self.stats['own_known_draws']+=1
            else:
                assert not self.pending[seat];self.pending[seat]=True;self.sizes[seat]+=1;self.stats['opponent_hidden_draws']+=1
            return
        if action==2 and seat is not None:
            tile=event['tile']
            if event['tsumogiri']:
                assert self.pending[seat]
                pool=self.pool();self.weights*=np.maximum(pool[:,tile],0)/np.maximum(pool.sum(1),1)
                # Integrating out a draw-and-discard leaves the concealed hand unchanged.
                self.stats['tsumogiri_updates']+=1
            else:
                self.weights*=self.hands[:,seat,tile]>0
                if self.pending[seat]:self.unknown_draw(seat)
                self.hands[:,seat,tile]-=1;self.stats['tedashi_updates']+=1
            self.pending[seat]=False;self.sizes[seat]-=1;self.remaining[tile]-=1;self.normalize()
        elif action==3 and seat is not None:
            consumed=event['consumed']
            if self.pending[seat]:self.unknown_draw(seat,consumed)
            else:self.weights*=(self.hands[:,seat]>=consumed).all(1)
            self.hands[:,seat]-=consumed;self.remaining-=consumed;self.sizes[seat]-=int(consumed.sum());self.pending[seat]=False
            self.normalize();self.stats['meld_updates']+=1;self.stats[event['meld_type']+'_updates']+=1
        elif action==5:
            tile=event['tile'];pool=self.pool();self.weights*=np.maximum(pool[:,tile],0)/np.maximum(pool.sum(1),1)
            self.remaining[tile]-=1;self.normalize();self.stats['dora_updates']+=1
    def query(self,cnn,remaining,sizes):
        assert not np.any(self.pending),'Evaluation decision has an unresolved opponent draw'
        assert np.array_equal(self.remaining,remaining) and np.array_equal(self.sizes,sizes)
        ix=self.rng.choice(PARTICLES,PARTICLES,replace=True,p=self.weights);self.hands=self.hands[ix].copy()
        self.guide=cnn
        # 25% current-CNN proposals preserve diversity; 75% retain sequential ancestry.
        self.hands[-32:]=self.replenish(32);self.weights.fill(1/PARTICLES);self.stats['queries']+=1;self.stats['query_refresh_particles']+=32
        assert (self.hands>=0).all() and (self.hands<=4).all()
        assert np.array_equal(self.hands.sum(-1),np.broadcast_to(sizes,(PARTICLES,3)))
        assert np.all(self.hands.sum(1)<=remaining)
        return self.hands.astype(np.uint8).copy()

def game_candidates(game,states,remaining,sizes,cnn_probabilities,seeds):
    import xml.etree.ElementTree as ET
    from pifw_ron_arrow_audit import xml_bytes
    observer=int.from_bytes(hashlib.sha256(f'2026120901:{game["game_id"]}'.encode()).digest()[:8],'big')%4
    n=len(states);where={int(s):i for i,s in enumerate(states)}
    filters=[Filter(observer,int.from_bytes(hashlib.sha256(f'{seed}:{game["game_id"]}:sequential'.encode()).digest()[:8],'big')) for seed in seeds]
    seq=np.empty((len(seeds),n,PARTICLES,3,34),np.uint8);ind=np.empty_like(seq);seen=set()
    root=ET.fromstring(xml_bytes(game))
    for event in public_stream(root,observer):
        for f in filters:f.update(event)
        state=event['state_index']
        if state in where:
            i=where[state];seen.add(state)
            for si,(seed,f) in enumerate(zip(seeds,filters)):
                seq[si,i]=f.query(cnn_probabilities[si,i],remaining[i],sizes[i])
                rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'{seed}:{game["game_id"]}:{state}:static'.encode()).digest()[:8],'big'))
                ind[si,i]=sample_worlds(remaining[i],sizes[i],rng,guide=cnn_probabilities[si,i]).astype(np.uint8)
        if len(seen)==n:break
    assert seen==set(where)
    return dict(sequential=seq,independent=ind),[dict(f.stats) for f in filters]
