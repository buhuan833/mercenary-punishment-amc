"""唯一群组结算源；四策略人数均包含焦点个体。收益与总账独立计算并验证。"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import math
import numpy as np
from .config import Model, C,D,H,P,G

WEIGHTS=np.array([1,6,36,216],dtype=np.int64)
LEDGER=('loss_H','loss_P','fine_H','fine_P','loss_total','welfare',
        'gross_output','net_production','transfer','contact_HD','contact_PD')
LOSS_INDEX=LEDGER.index('loss_total')

@dataclass
class Account:
    counts: tuple
    payoffs: np.ndarray
    ledger: dict
    def verify(self,p:Model):
        n=np.asarray(self.counts); present=n>0
        actual=float(n[present]@self.payoffs[present])
        expected=(p.r-1)*p.c*(n[C]+n[P])-self.ledger['loss_total']
        if not math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-11):
            raise ArithmeticError(f'群组收支不平衡：{self.counts}: {actual} != {expected}')
        return actual-expected

def compositions():
    for c in range(G+1):
        for d in range(G-c+1):
            for h in range(G-c-d+1): yield (c,d,h,G-c-d-h)

def group_account(counts,p:Model=Model()):
    a=np.asarray(counts)
    if (a.shape!=(4,) or not np.issubdtype(a.dtype,np.integer) or
        np.any(a<0) or a.sum()!=G):
        raise ValueError('counts必须是按C,D,H,P排列、和为5的四个非负整数')
    nc,nd,nh,np_=map(int,a)
    contributors=nc+np_
    B=p.r*p.c*contributors/G
    I=int(nh>0)
    transfer=p.b*(nc+np_)*I
    pay=np.full(4,np.nan)
    if nc: pay[C]=B-p.c-p.b*I
    if nd: pay[D]=B-p.f*(nh+np_)
    if nh: pay[H]=B-p.m+transfer/nh
    if np_: pay[P]=B-p.c-p.b*I-p.gamma*nd
    eh=p.m*nh; ep=p.gamma*np_*nd
    fh=p.f*nh*nd; fp=p.f*np_*nd
    loss=eh+ep+fh+fp
    ledger=dict(zip(LEDGER,[eh,ep,fh,fp,loss,float(a[a>0]@pay[a>0]),
                            p.r*p.c*contributors,(p.r-1)*p.c*contributors,
                            transfer,nh*nd,np_*nd]))
    result=Account(tuple(map(int,a)),pay,ledger)
    result.verify(p)
    return result

@dataclass
class Tables:
    payoffs: np.ndarray
    ledger: np.ndarray
    valid: np.ndarray

def tables(p:Model):
    pay=np.full((6**4,4),np.nan); led=np.full((6**4,len(LEDGER)),np.nan)
    valid=np.zeros(6**4,dtype=np.bool_)
    for counts in compositions():
        code=int(np.asarray(counts)@WEIGHTS)
        acc=group_account(counts,p)
        pay[code]=acc.payoffs; led[code]=[acc.ledger[k] for k in LEDGER];valid[code]=True
    return Tables(pay,led,valid)
