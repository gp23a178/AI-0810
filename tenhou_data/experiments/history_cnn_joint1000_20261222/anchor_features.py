"""Causal riichi-anchor tags from visible prefix only."""
import numpy as np
CATEGORIES=('declaration','pre3_tedashi','post3_tsumogiri')
def groups_for_seat(events,seat):
    ev=np.asarray(events);ev=ev[ev[:,1]!=0]
    markers=np.flatnonzero((ev[:,0]==seat)&(ev[:,1]==10)&((ev[:,3]&1)==0))
    if not len(markers):return None
    marker=int(markers[0])
    after=np.flatnonzero((np.arange(len(ev))>marker)&(ev[:,0]==seat)&(ev[:,1]==3))
    if not len(after):return None
    declaration=int(after[0]);turn=int(ev[declaration,5])
    before=np.flatnonzero((np.arange(len(ev))<declaration)&(ev[:,0]==seat)&(ev[:,1]==3))
    pre=before[((ev[before,3]&1)==0)&(ev[before,5]<turn)&(ev[before,5]>=max(1,turn-3))]
    post=after[after>declaration];post=post[(ev[post,3]&1)==1][-3:]
    return dict(indices=[np.array([declaration]),pre,post],events=ev,turn=turn,marker=marker,declaration=declaration)
def aggregate(events):
    n=len(events);count=np.zeros((n,3,34,3),np.float32);known=np.zeros((n,3),bool)
    for i,ev in enumerate(events):
        for j in range(3):
            g=groups_for_seat(ev,j+1)
            if g is None:continue
            known[i,j]=True
            for category,indices in enumerate(g['indices']):
                kinds=g['events'][indices,2].astype(int)-1
                assert np.all((kinds>=0)&(kinds<34))
                np.add.at(count[i,j],(kinds,np.full(len(kinds),category)),.25)
    tile=np.arange(34)[:,None];off=np.arange(-2,3)[None,:];near=tile+off
    valid=(off==0)|((tile<27)&(near>=0)&(near<27)&(near//9==tile//9))
    result=count[:,:,np.clip(near,0,33)]*valid[None,None,:,:,None]
    return result.reshape(n,3,34,15),known
def self_test():
    e=np.zeros((1,256,6),np.uint8)
    e[0,:9]=[[1,3,4,0,4,2],[1,3,6,1,4,3],[1,3,3,0,4,4],[1,10,0,0,4,4],[1,3,5,0,4,5],[1,10,0,1,4,5],[1,2,0,0,4,5],[1,3,7,1,4,6],[1,3,8,0,4,7]]
    g=groups_for_seat(e[0],1)
    assert [a.tolist() for a in g['indices']]==[[4],[0,2],[7]]
    f,k=aggregate(e);f=f.reshape(1,3,34,5,3)
    assert f[0,0,4,2,0]==.25 and f[0,0,4,1,1]==.25 and f[0,0,4,0,1]==.25
    assert f[0,0,4,4,2]==.25
    for end in (3,4):
        prefix=e.copy();prefix[:,end:]=0
        ff,kk=aggregate(prefix);assert not ff.any() and not kk.any()
    prefix=e.copy();prefix[:,5:]=0
    assert aggregate(prefix)[1][0,0]
    truncated=e.copy();truncated[0,:4]=0
    assert not aggregate(truncated)[1].any(),'Acceptance marker alone must not become a new declaration'
    assert not f[:,1:].any()
    assert not f[:,:,27:,[0,1,3,4]].any()
    return dict(duplicate_reach_markers_handled=True,pending_declaration_no_future_tile=True,future_prefix_not_used=True,post_tedashi_excluded=True,truncated_anchor_unknown=True,no_seat_or_suit_mixing=True)
