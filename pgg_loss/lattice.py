"""周期方格；不同机制共享初始出资位置和惩罚者总比例。"""
import numpy as np
from .config import C,D,H,P,G,Config
from .model import WEIGHTS

def groups(L):
    x=np.arange(L*L,dtype=np.int64).reshape(L,L)
    return np.stack([x,np.roll(x,1,0),np.roll(x,-1,0),
                     np.roll(x,1,1),np.roll(x,-1,1)],axis=-1).reshape(-1,G)

def integer_counts(proportions,V):
    raw=np.asarray(proportions,dtype=float)*V
    n=np.floor(raw).astype(int)
    order=np.argsort(-(raw-n),kind='stable')
    n[order[:V-n.sum()]]+=1
    return n

def initialize(cfg:Config):
    s=cfg.sim; V=s.L*s.L
    nq,_=integer_counts((s.initial_q,1-s.initial_q),V)
    nx,_=integer_counts((s.initial_punishers,1-s.initial_punishers),V)
    rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,314159]))
    order=rng.permutation(V)
    contributors=order[:nq];noncontributors=order[nq:]
    out=np.full(V,D,dtype=np.int8);out[contributors]=C
    if cfg.mechanism=='H':nh,np_=nx,0
    elif cfg.mechanism=='P':nh,np_=0,nx
    elif cfg.mechanism=='HP':nh,np_=integer_counts((s.mix_H_share,1-s.mix_H_share),nx)
    else:nh,np_=0,0
    if nh>len(noncontributors) or np_>len(contributors):
        raise ValueError('整数化后初始出资者/非出资者人数不足以放置P/H惩罚者')
    out[noncontributors[:nh]]=H
    out[contributors[:np_]]=P
    return out

def encode(grid,group_array):
    return WEIGHTS[grid[group_array]].sum(axis=1).astype(np.int64)
