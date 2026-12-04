"""Allocate concealed copies to maximize model-expected min(predicted, actual) matches."""
import numpy as np
from moderu_jikko import allocate_hands

COST_SCALE=1_000_000_000


def validated_probabilities(probabilities, remaining, sizes):
    p=np.asarray(probabilities,dtype=np.float64)
    r=np.asarray(remaining); s=np.asarray(sizes)
    if (r.ndim!=1 or s.ndim!=1 or r.dtype.kind not in 'iu' or s.dtype.kind not in 'iu'
            or (r<0).any() or (r>4).any() or (s<0).any() or s.sum()>r.sum()):
        raise ValueError('Invalid public remaining copies or concealed sizes')
    if (p.shape!=(len(s),len(r),5) or not np.isfinite(p).all() or (p<0).any()
            or not np.allclose(p.sum(-1),1,atol=1e-6,rtol=0)):
        raise ValueError('Count probabilities must have shape players x kinds x 5 and sum to one')
    k=np.arange(5)[None,None,:]
    impossible=(k>r[None,:,None]) | (k>s[:,None,None])
    if (p[impossible]>1e-8).any():
        raise ValueError('Positive probability on publicly impossible count')
    p=np.where(impossible,0,p)
    return p/p.sum(-1,keepdims=True),r,s


def tail_probabilities(probabilities):
    p=np.asarray(probabilities,dtype=np.float64)
    return np.flip(np.cumsum(np.flip(p[:,:,1:],axis=-1),axis=-1),axis=-1)


def allocate_max_expected_overlap(probabilities, remaining, sizes):
    p,r,s=validated_probabilities(probabilities,remaining,sizes)
    tails=tail_probabilities(p)
    hands=allocate_hands(np.zeros(p.shape[:2]),r,s,marginal_gains=tails)
    unknown=r-hands.sum(axis=0)
    if (unknown<0).any() or not np.array_equal(hands.sum(axis=1),s):
        raise RuntimeError('Overlap allocation violates physical copy constraints')
    return hands,unknown


def model_expected_overlap(hands,probabilities):
    """Sum P(actual>=k) for each included k-th copy; does not use the true hand."""
    tails=tail_probabilities(probabilities)
    included=np.arange(1,5)[None,None,:]<=np.asarray(hands)[:,:,None]
    return float((tails*included).sum())
