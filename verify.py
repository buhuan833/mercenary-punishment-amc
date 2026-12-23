from pathlib import Path
import json,argparse,os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import pandas as pd,numpy as np,simulate
root=Path(__file__).resolve().parent
def rerun(name,n,workers):
 rows=pd.read_csv(root/name)
 if n: rows=rows.head(n)
 jobs=[]
 for item in rows.to_dict('records'):
  job={k:item[k] for k in ['mechanism','seed','r','f','m','gamma','total','burn','aggregate_only','d','p'] if k in item}
  job.update(label=Path(name).stem,snapshots=json.loads(item.get('snapshots','[]')))
  jobs.append(job)
 results=simulate.execute(jobs,Path(name).stem,workers)
 keys=['mechanism','seed','r','f','m','gamma']+(['d'] if 'd' in rows else [])
 cols=['q_mean','w_mean','loss_mean','q_final','cumulative_system_loss']
 def aligned(x):return x.sort_values(keys)[cols].to_numpy()
 np.testing.assert_allclose(aligned(pd.DataFrame(results)),aligned(rows),atol=1e-7,rtol=1e-8)
 print(name,len(rows),'verified')
simulate.ROOT=root/'checks'
if __name__=='__main__':
 a=argparse.ArgumentParser()
 a.add_argument('--limit',type=int,default=1,help='Runs per table, 0 for all (expensive)')
 a.add_argument('--workers',type=int,default=2)
 args=a.parse_args()
 (simulate.ROOT/'qa').mkdir(exist_ok=True,parents=True)
 for file in ['sweep.csv','spatial.csv','rf51/results.csv','fig8/runs_used.csv']:rerun(file,args.limit,args.workers)
