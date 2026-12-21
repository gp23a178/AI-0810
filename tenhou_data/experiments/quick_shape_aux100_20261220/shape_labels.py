"""Teacher-only targets, never model inputs."""
import numpy as np
from mahjong.shanten import Shanten
CLASSES=(7,7,5,4)
LABEL_NAMES=('current_shanten_capped6','kinds_at_least2','kinds_at_least3','kinds_equal4')
def derive(y,x,feature_names):
    y=np.asarray(y);assert y.ndim==3 and y.shape[1:]==(3,34)
    out=np.zeros(y.shape[:2]+(4,),np.int32)
    for j in range(3):
        meld=x[:,feature_names.index(f'seat{j+1}_meld_count')]>0
        for i in range(len(y)):
            sh=Shanten.calculate_shanten(tuple(int(v) for v in y[i,j]),use_chiitoitsu=not bool(meld[i]),use_kokushi=not bool(meld[i]))
            assert sh>=0
            out[i,j,0]=min(6,sh)
    for k in (2,3,4):out[:,:,k-1]=(y>=k).sum(-1)
    for j,c in enumerate(CLASSES):assert np.all((out[:,:,j]>=0)&(out[:,:,j]<c))
    return out
def self_test(feature_names):
    x=np.zeros((3,len(feature_names)),np.uint8);y=np.zeros((3,3,34),np.uint8)
    # Three sequences, east triplet, south single: closed tenpai.
    y[0,:,0:3]=1;y[0,:,9:12]=1;y[0,:,18:21]=1;y[0,:,27]=3;y[0,:,28]=1
    # Six distinct pairs plus one single: chiitoitsu tenpai.
    y[1,:,np.arange(0,12,2)]=2;y[1,:,20]=1
    # With one exposed meld: two sequences, triplet, single.
    y[2,:,0:3]=1;y[2,:,9:12]=1;y[2,:,27]=3;y[2,:,28]=1
    for j in range(3):x[2,feature_names.index(f'seat{j+1}_meld_count')]=1
    out=derive(y,x,feature_names)
    assert np.all(out[:,:,0]==0)
    assert np.array_equal(out[:,0,1:],np.array([[1,1,0],[6,0,0],[1,1,0]]))
    q=y[:1].copy();q[:,:,27]=4;q[:,:,0]=0
    qo=derive(q,x[:1],feature_names)
    assert np.all(qo[:,:,1:]==np.array([1,1,1]))
    return dict(known_closed_tenpai=True,chiitoitsu=True,open_tenpai=True,quad_counts_once_at_each_threshold=True)
