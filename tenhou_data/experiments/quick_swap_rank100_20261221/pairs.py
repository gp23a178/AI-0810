"""Feasible one-tile swaps derived only from training teachers."""
import numpy as np
MAX_PAIRS=16
def edge(seat,tile,copy):return (seat*34+tile)*4+(copy-1)
def construct_one(hand,truth,available,rng):
    h=hand.astype(int);y=truth.astype(int);slack=available-h.sum(0);pool=[]
    before=int(np.minimum(h,y).sum())
    for seat in range(3):
        donors=np.flatnonzero(h[seat]>y[seat]);receivers=np.flatnonzero(h[seat]<y[seat])
        for a in donors:
            for b in receivers:
                if slack[b]>0 and h[seat,b]<4:
                    ix=[edge(seat,b,h[seat,b]+1),edge(seat,a,h[seat,a]),0,0]
                    pool.append((ix,[1,-1,0,0],1,0,[seat,int(a),int(b),-1]))
                for other in range(3):
                    if other==seat or h[other,b]==0 or h[other,a]>=4:continue
                    gain=1-int(h[other,b]<=y[other,b])+int(h[other,a]<y[other,a])
                    if gain<=0:continue
                    ix=[edge(seat,b,h[seat,b]+1),edge(seat,a,h[seat,a]),edge(other,a,h[other,a]+1),edge(other,b,h[other,b])]
                    pool.append((ix,[1,-1,1,-1],gain,1,[seat,int(a),int(b),other]))
    # Canonicalize identical candidate changes arising from opposite seat order.
    unique={}
    for item in pool:
        key=tuple(sorted((int(i),int(s)) for i,s in zip(item[0],item[1]) if s))
        unique.setdefault(key,item)
    pool=list(unique.values())
    if len(pool)>MAX_PAIRS:pool=[pool[i] for i in rng.choice(len(pool),MAX_PAIRS,replace=False)]
    result=[]
    for item in pool:
        seat,a,b,other=item[4];candidate=h.copy();candidate[seat,a]-=1;candidate[seat,b]+=1
        if other>=0:candidate[other,b]-=1;candidate[other,a]+=1
        assert np.array_equal(candidate.sum(-1),h.sum(-1))
        assert np.all(candidate>=0) and np.all(candidate<=4) and np.all(candidate.sum(0)<=available)
        assert int(np.minimum(candidate,y).sum())-before==item[2]>0
        result.append((item,candidate))
    return result,len(unique)

def self_test():
    h=np.zeros((3,34),int);y=h.copy();h[0,0]=1;y[0,1]=1
    avail=np.zeros(34,int);avail[:2]=1
    pairs,total=construct_one(h,y,avail,np.random.default_rng(1))
    assert total==1 and pairs[0][0][2]==1 and pairs[0][1][0,1]==1
    h[1,1]=1;y[1,0]=1
    pairs,total=construct_one(h,y,avail,np.random.default_rng(1))
    assert any(item[0][2]==2 and item[0][3]==1 for item in pairs)
    for item,candidate in pairs:assert np.all(candidate.sum(0)<=avail)
    same,total=construct_one(y,y,avail,np.random.default_rng(1));assert not same and total==0
    return dict(within_seat_swap=True,cross_seat_shared_supply=True,positive_teacher_gain=True,correct_hand_has_no_pairs=True)
