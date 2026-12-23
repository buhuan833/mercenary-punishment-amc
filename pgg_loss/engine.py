"""状态、观测及checkpoint。观测不使用随机数，不改变演化轨迹。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .config import Config,C,D,H,P,G,STRATEGIES,MECHANISMS
from .model import tables,WEIGHTS,LEDGER,LOSS_INDEX
from .lattice import groups,initialize,encode
from .kernel import NUMBA,advance_python,advance_numba

class Engine:
    def __init__(self,cfg:Config,grid=None):
        self.cfg=cfg;self.V=cfg.sim.L**2;self.groups=groups(cfg.sim.L);self.tables=tables(cfg.model)
        self.grid=initialize(cfg) if grid is None else np.asarray(grid).reshape(-1).copy()
        if (self.grid.size!=self.V or not np.issubdtype(self.grid.dtype,np.integer) or
            not set(np.unique(self.grid)).issubset(MECHANISMS[cfg.mechanism])):
            raise ValueError('初始格点尺寸或策略不合法')
        self.grid=self.grid.astype(np.int8)
        self.codes=encode(self.grid,self.groups)
        self.population=np.bincount(self.grid,minlength=4).astype(np.int64)
        self.first_absence=np.where(self.population==0,0,-1).astype(np.int64)
        stream={'H':11,'P':22,'HP':33,'CD':44}[cfg.mechanism]
        self.rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,stream,271828]))
        self.mcs=0;self.loss_sum=float(self.tables.ledger[self.codes,LOSS_INDEX].sum())
        self.cumulative_loss=0.;self.cumulative_welfare=0.
        if cfg.sim.backend=='numba' and not NUMBA:raise RuntimeError('请安装numba或选择python后端')
        self.backend='numba' if NUMBA and cfg.sim.backend!='python' else 'python'
        self.kernel=advance_numba if self.backend=='numba' else advance_python

    def advance(self,target:int):
        if not isinstance(target,int) or target<self.mcs:raise ValueError('目标MCS不能小于当前位置')
        p=self.cfg.model
        self.loss_sum,self.cumulative_loss,self.cumulative_welfare=self.kernel(
            self.grid,self.groups,self.codes,self.population,self.tables.payoffs,
            self.tables.ledger[:,LOSS_INDEX],WEIGHTS,self.cfg.sim.K,self.rng,
            self.mcs*self.V,(target-self.mcs)*self.V,self.first_absence,
            self.loss_sum,self.cumulative_loss,self.cumulative_welfare,(p.r-1)*p.c)
        self.mcs=target

    def observe(self):
        if not np.array_equal(self.codes,encode(self.grid,self.groups)):
            raise ArithmeticError('群组缓存不同步')
        if not np.array_equal(self.population,np.bincount(self.grid,minlength=4)):
            raise ArithmeticError('人数缓存不同步')
        hist=np.bincount(self.codes,minlength=len(self.tables.valid));used=np.flatnonzero(hist)
        if not np.all(self.tables.valid[used]):raise ArithmeticError('群组编码错误')
        amounts=hist[used]@self.tables.ledger[used]/(G*self.V)
        row={'time_mcs':self.mcs}
        for i,s in enumerate(STRATEGIES):
            row['N_'+s]=int(self.population[i]);row['rho_'+s]=float(self.population[i]/self.V)
        row.update({k:float(v) for k,v in zip(LEDGER,amounts)})
        row['q']=row['rho_C']+row['rho_P'];row['execution_loss']=row['loss_H']+row['loss_P']
        row['fine_loss']=row['fine_H']+row['fine_P']
        row['welfare_total_per_round']=row['welfare']*G*self.V
        row['loss_total_per_round']=row['loss_total']*G*self.V
        ideal=(self.cfg.model.r-1)*self.cfg.model.c
        row['welfare_gap']=ideal-row['welfare']
        row['cumulative_loss']=self.cumulative_loss;row['cumulative_welfare']=self.cumulative_welfare
        row['all_four_present']=int(np.all(self.population>0))
        row['monomorphic']=int(np.count_nonzero(self.population)==1)
        row['accounting_error']=abs(row['welfare']-(ideal*row['q']-row['loss_total']))
        row['cache_error']=abs(row['loss_total']-self.loss_sum/(G*self.V))
        if max(row['accounting_error'],row['cache_error'])>1e-8*max(1.,row['loss_total']):
            raise ArithmeticError(f'全局核算不一致：{row}')
        if not all(np.isfinite(v) for v in row.values()):raise ArithmeticError('观测含非有限数')
        return row

    def snapshot(self,field='strategy'):
        if field=='strategy':x=self.grid.copy()
        elif field=='cooperation':x=((self.grid==C)|(self.grid==P)).astype(float)
        elif field=='loss':x=self.tables.ledger[self.codes,LOSS_INDEX]/G
        elif field=='execution':x=(self.tables.ledger[self.codes,0]+self.tables.ledger[self.codes,1])/G
        elif field=='contact_PD':x=self.tables.ledger[self.codes,LEDGER.index('contact_PD')]/G
        else:raise ValueError('未知快照字段')
        return x.reshape(self.cfg.sim.L,self.cfg.sim.L)

    def save(self,path,code_hash):
        path=Path(path);tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,grid=self.grid,mcs=self.mcs,population=self.population,
                first_absence=self.first_absence,loss_sum=self.loss_sum,
                cumulative_loss=self.cumulative_loss,cumulative_welfare=self.cumulative_welfare,
                rng=json.dumps(self.rng.bit_generator.state),
                config=json.dumps(self.cfg.to_dict(),sort_keys=True),code_hash=code_hash)
        tmp.replace(path)

    @classmethod
    def restore(cls,path,cfg,code_hash):
        with np.load(path,allow_pickle=False) as d:
            if json.loads(str(d['config']))!=json.loads(json.dumps(cfg.to_dict())):
                raise ValueError('断点配置不同，不能续跑')
            if str(d['code_hash'])!=code_hash:raise ValueError('源码已变化，不能混用旧断点')
            e=cls(cfg,d['grid']);e.mcs=int(d['mcs']);e.population=d['population'].copy()
            e.first_absence=d['first_absence'].copy();e.loss_sum=float(d['loss_sum'])
            e.cumulative_loss=float(d['cumulative_loss']);e.cumulative_welfare=float(d['cumulative_welfare'])
            e.rng.bit_generator.state=json.loads(str(d['rng']))
        e.observe();return e
