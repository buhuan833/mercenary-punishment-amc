"""L=100 evidence upgrade. Original model/engine are read-only.
Exact shortcuts only for global observables that cannot change in closed
classes: monomorphic strategies, or C/P-only configurations (aggregate-only
runs). No spatial state is synthesized after an aggregate closure.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys,json,hashlib,time,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
from pgg_loss.config import Config,C,D,H,P,G
from pgg_loss.engine import Engine
from pgg_loss.lattice import integer_counts

def run(job):
 label=job['label'];key=json.dumps(job,sort_keys=True,separators=(',',':'));uid=hashlib.sha256(key.encode()).hexdigest()[:20]
 dest=ROOT/'runs'/label/uid;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text(encoding='utf-8'))
 L=100;V=L*L;total=job.get('total',30000);burn=job.get('burn',total//2);mech=job['mechanism'];seed=job['seed']
 cfgdata={'model':{'r':job.get('r',3.5),'c':1.,'f':job.get('f',2.),'m':job.get('m',.8),'gamma':job.get('gamma',.5),'b':.3},'sim':{'L':L,'burn_in':burn,'measure':total-burn,'sample_every':100,'K':.5,'initial_q':.6,'initial_punishers':job.get('p',.2),'snapshots':[],'log_points':0,'checkpoint_every':0,'backend':'numba'},'mechanism':mech,'seed':seed}
 grid=None
 if 'd' in job:
  nd,nx,nc=integer_counts((job['d'],job.get('p',.2),1-job['d']-job.get('p',.2)),V)
  order=np.random.default_rng(np.random.SeedSequence([seed,20261030])).permutation(V)
  grid=np.full(V,C,dtype=np.int8);grid[order[:nd]]=D;grid[order[nd:nd+nx]]=H if mech=='H' else P
  cfgdata['sim']['initial_q']=(nc+(nx if mech=='P' else 0))/V
 cfg=Config.from_dict(cfgdata);eng=Engine(cfg,grid);started=time.time()
 snapshots=job.get('snapshots',[]);aggregate=job.get('aggregate_only',False)
 times=set(range(0,total+1,100))|{total,0}|set(snapshots)
 if not aggregate:times|=set(map(int,np.rint(np.geomspace(1,total,180))))|{10,50}
 rows=[];closed=False;closure=None;last=None;initial=eng.observe()
 for t in sorted(times):
  if closed:
   dt=t-last['time_mcs'];obs={k:last[k] for k in ('q','welfare','loss_total','loss_total_per_round','accounting_error','cache_error')}
   obs['time_mcs']=t;obs['cumulative_loss']=last['cumulative_loss']+dt*last['loss_total']
  else:
   # A monomorphic state stays identical; advancing time needs no random draws.
   if np.count_nonzero(eng.population)==1 and t>eng.mcs:
    current=eng.observe();dt=t-eng.mcs
    eng.cumulative_loss+=dt*current['loss_total'];eng.cumulative_welfare+=dt*current['welfare'];eng.mcs=t
   else:eng.advance(int(t))
   observed=eng.observe()
   assert observed['accounting_error']<1e-8 and observed['cache_error']<1e-8
   obs={k:observed[k] for k in ('time_mcs','q','welfare','loss_total','loss_total_per_round','cumulative_loss','accounting_error','cache_error')}
   if not aggregate:
    obs.update({k:observed[k] for k in ('rho_C','rho_D','rho_H','rho_P')})
   if t in snapshots:np.save(dest/f'grid_{t:08d}.npy',eng.snapshot())
   if aggregate and (np.count_nonzero(eng.population)==1 or (eng.population[D]==0 and eng.population[H]==0)):
    closed=True;closure={'at_mcs':t,'reason':'monomorphic' if np.count_nonzero(eng.population)==1 else 'C/P only; q=1, loss=0 and welfare=r-1 invariant','no_future_spatial_states_claimed':True}
  rows.append(obs);last=obs
 frame=pd.DataFrame(rows);frame['cumulative_system_loss']=frame.cumulative_loss*G*V
 late=frame[(frame.time_mcs>burn)&(frame.time_mcs%100==0)]
 assert len(late)==(total-burn)//100
 frame.to_csv(dest/'timeseries.csv',index=False)
 (dest/'config.json').write_text(json.dumps(cfgdata,indent=2),encoding='utf-8')
 final=frame.iloc[-1].to_dict()
 result={**job,'run_id':uid,'L':L,'total':total,'burn':burn,'initial_q':initial['q'],'initial_D':initial['rho_D'],'initial_punishers':initial['rho_H']+initial['rho_P'],'q_mean':float(late.q.mean()),'w_mean':float(late.welfare.mean()),'loss_mean':float(late.loss_total.mean()),'q_final':float(final['q']),'cumulative_system_loss':float(final['cumulative_system_loss']),'success_q02':bool(late.q.mean()>=.2),'success_q05':bool(late.q.mean()>=.5),'final':final,'closure':closure,'path':str(dest.relative_to(ROOT)),'elapsed_sec':time.time()-started}
 (dest/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 return result

def execute(jobs,name,workers=6):
 results=[];start=time.time()
 with ProcessPoolExecutor(max_workers=workers) as pool:
  futures=[pool.submit(run,j) for j in jobs]
  try:
   for f in as_completed(futures):
    results.append(f.result())
    if len(results)%24==0 or len(results)==len(jobs):print(f'{name} {len(results)}/{len(jobs)} elapsed={time.time()-start:.0f}s',flush=True)
  except BaseException:
   for f in futures:f.cancel()
   raise
 pd.DataFrame([{k:v for k,v in r.items() if k not in ('final','closure')} for r in results]).to_csv(ROOT/(name+'.csv'),index=False)
 (ROOT/'qa'/(name+'_summary.json')).write_text(json.dumps(results,indent=2),encoding='utf-8')
 return results
