"""Public discard kind x absolute phase/relative age x tedashi/tsumogiri."""
import numpy as np

KINDS=34
OFFSETS=(-2,-1,0,1,2)

def aggregate(events):
    """Only visible discard events: seat, action, visible kind, flags, public turn."""
    n=len(events)
    phase=np.zeros((n,3,34,3,2),np.float32)
    age=np.zeros_like(phase)
    for i,padded in enumerate(events):
        for j in range(3):
            e=padded[(padded[:,0]==j+1)&(padded[:,1]==3)]
            if not len(e):continue
            assert np.all((e[:,2]>=1)&(e[:,2]<=34))
            assert np.all((e[:,5]>=1)&(e[:,5]<=24))
            turn=e[:,5].astype(int);k=e[:,2].astype(int)-1;typ=(e[:,3]&1).astype(int)
            absolute=np.where(turn<=6,0,np.where(turn<=12,1,2))
            distance=turn.max()-turn
            recent=np.where(distance<=2,0,np.where(distance<=5,1,2))
            np.add.at(phase[i,j],(k,absolute,typ),.25)
            np.add.at(age[i,j],(k,recent,typ),.25)
    kinds=np.arange(34);near=kinds[:,None]+np.array(OFFSETS)
    valid=(near==kinds[:,None])|((kinds[:,None]<27)&(near>=0)&(near<27)&(near//9==kinds[:,None]//9))
    ix=np.clip(near,0,33)
    p=phase[:,:,ix]*valid[None,None,:,:,None,None]
    a=age[:,:,ix]*valid[None,None,:,:,None,None]
    joint=np.concatenate([p.reshape(n,3,34,30),a.reshape(n,3,34,30)],-1)
    temporal=np.concatenate([p.sum(-1).reshape(n,3,34,15),a.sum(-1).reshape(n,3,34,15)],-1)
    typed=p.sum(-2).reshape(n,3,34,10)
    total=p.sum((-1,-2))
    assert np.allclose(total,a.sum((-1,-2)))
    return dict(total=total,time=temporal,type=typed,joint=joint)

def self_check():
    e=np.zeros((1,256,6),np.uint8)
    # Opponent 1, target kind 5: turn2 tedashi(red), turn8 tsumogiri, turn14 tedashi.
    e[0,:4]=[[1,3,5,2,4,2],[1,3,5,1,4,8],[1,3,5,0,4,14],[2,3,6,1,4,1]]
    f=aggregate(e);p=f['joint'][0,0,4,:30].reshape(5,3,2)
    assert np.array_equal(p[2],np.array([[.25,0],[0,.25],[.25,0]]))
    a=f['joint'][0,0,4,30:].reshape(5,3,2)
    assert np.array_equal(a[2],np.array([[.25,0],[0,0],[.25,.25]]))
    assert f['total'][0,0,4,2]==.75 and f['type'][0,0,4].reshape(5,2)[2,0]==.5
    assert f['total'][0,1,4,3]==.25 and np.all(f['joint'][0,2]==0)
    # Suit boundaries and honors do not wrap; red flag is independent of tsumogiri bit.
    assert np.all(f['total'][0,0,27,[0,1,3,4]]==0)
    red=e.copy();red[:,:,3]^=2
    assert all(np.array_equal(v,aggregate(red)[k]) for k,v in f.items())
    # All hidden draws and non-discard events must have no effect.
    changed=e.copy();changed[0,6]=[1,2,33,3,4,15]
    assert all(np.array_equal(v,aggregate(changed)[k]) for k,v in f.items())
    shuffled=e.copy();shuffled[0,:4]=e[0,[2,0,3,1]]
    assert all(np.array_equal(v,aggregate(shuffled)[k]) for k,v in f.items())
    return dict(synthetic_known_bins=True,red_and_tsumogiri_bits_separate=True,
        hidden_draws_ignored=True,suits_do_not_wrap=True,seat_separation=True,uses_recorded_public_turn=True)
