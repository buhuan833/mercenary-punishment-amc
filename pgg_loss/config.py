"""V3.1 模型：P 出资、H 不出资；罚金不回流、逐人累加处罚。

金额单位为每次群组参与；主模型无突变。拒绝 V1/V2 的回流和贡献开关。
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, fields
from numbers import Real, Integral
from pathlib import Path
import json
import math

MODEL_ID = 'pgg-loss-v3.1-h-noncontributor'
C, D, H, P = range(4)
STRATEGIES = ('C', 'D', 'H', 'P')
G = 5
MECHANISMS = {'H': (C,D,H), 'P': (C,D,P), 'HP': (C,D,H,P), 'CD': (C,D)}

def number(x, name, lo=0., hi=None, strict=False):
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f'{name}必须是有限实数')
    if (x <= lo if strict else x < lo) or (hi is not None and x > hi):
        raise ValueError(f'{name}超出允许范围')

def integer(x, name, lo=0):
    if isinstance(x, bool) or not isinstance(x, Integral) or x < lo:
        raise ValueError(f'{name}必须是 >= {lo} 的整数')

@dataclass(frozen=True)
class Model:
    r: float = 3.0
    c: float = 1.0
    f: float = 1.0
    m: float = 1.4
    gamma: float = 0.5
    b: float = 0.3

    def __post_init__(self):
        # r=1 is the lower boundary of the social-dilemma scan.
        number(self.r,'r',1.)
        if self.r >= G: raise ValueError('G=5，扫描区要求1<=r<5')
        number(self.c,'c',0.,strict=True)
        for k in ('f','m','gamma','b'): number(getattr(self,k), k)

@dataclass(frozen=True)
class Simulation:
    L: int = 40
    burn_in: int = 2500
    measure: int = 2500
    sample_every: int = 10
    K: float = 0.5
    initial_q: float = 0.6
    initial_punishers: float = 0.2
    mix_H_share: float = 0.5
    snapshots: tuple[int,...] = (0,5,10,100,500,5000)
    log_points: int = 120
    checkpoint_every: int = 500
    backend: str = 'auto'
    drift_q: float = 0.02
    drift_money_atol: float = 0.02
    drift_money_rtol: float = 0.05

    def __post_init__(self):
        for key,lo in [('L',3),('burn_in',0),('measure',1),('sample_every',1),
                       ('log_points',0),('checkpoint_every',0)]:
            integer(getattr(self,key),key,lo)
        if self.measure % self.sample_every or self.burn_in % self.sample_every:
            raise ValueError('burn_in与measure必须为sample_every的整数倍')
        if self.checkpoint_every and self.checkpoint_every % self.sample_every:
            raise ValueError('checkpoint_every必须为sample_every的整数倍')
        number(self.K,'K',0.,strict=True)
        for k in ('initial_q','initial_punishers','mix_H_share'):
            number(getattr(self,k),k,0.,1.)
        for k in ('drift_q','drift_money_atol','drift_money_rtol'): number(getattr(self,k),k)
        object.__setattr__(self,'snapshots',tuple(self.snapshots))
        for t in self.snapshots: integer(t,'snapshot time',0)
        if len(set(self.snapshots)) != len(self.snapshots): raise ValueError('快照时刻不能重复')
        if self.backend not in ('auto','python','numba'): raise ValueError('backend错误')

    @property
    def total(self): return self.burn_in+self.measure

@dataclass(frozen=True)
class Config:
    model: Model = Model()
    sim: Simulation = Simulation()
    mechanism: str = 'H'
    seed: int = 101
    model_id: str = MODEL_ID

    def __post_init__(self):
        integer(self.seed,'seed')
        if self.mechanism not in MECHANISMS: raise ValueError('mechanism应为H/P/HP/CD')
        if self.model_id != MODEL_ID: raise ValueError('模型编号不匹配；不能使用旧模型配置或结果')
        s=self.sim
        h_fraction=s.initial_punishers*(1 if self.mechanism=='H' else
                                         s.mix_H_share if self.mechanism=='HP' else 0)
        p_fraction=s.initial_punishers*(1 if self.mechanism=='P' else
                                         1-s.mix_H_share if self.mechanism=='HP' else 0)
        if h_fraction>1-s.initial_q+1e-12 or p_fraction>s.initial_q+1e-12:
            raise ValueError('初始出资者/非出资者人数不足以放置P/H惩罚者')

    def to_dict(self): return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls,d):
        if not isinstance(d,dict): raise ValueError('配置必须是JSON对象')
        unknown=set(d)-{'model','sim','mechanism','seed','model_id'}
        if unknown: raise ValueError(f'未知配置字段：{sorted(unknown)}')
        for k,typ in [('model',Model),('sim',Simulation)]:
            if not isinstance(d.get(k,{}),dict): raise ValueError(k+'应为对象')
            extra=set(d.get(k,{}))-{f.name for f in fields(typ)}
            if extra: raise ValueError(f'{k}含未知/旧模型字段：{sorted(extra)}')
        return cls(Model(**d.get('model',{})),Simulation(**d.get('sim',{})),
                   d.get('mechanism','H'),d.get('seed',101),d.get('model_id',MODEL_ID))

    @classmethod
    def load(cls,path): return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8-sig')))
