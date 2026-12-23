"""Paired 10-seed initial-D comparisons. Columns vary cost, then fine. Rows show q and w."""
from pathlib import Path
import sys
import numpy as np,pandas as pd, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'runs_used.csv')
assert len(df)==df.run_id.nunique()==350
for k,v in dict(r=3.5,m=.8,L=100,total=12000,burn=6000,initial_punishers=.2).items():assert np.allclose(df[k],v)
assert np.allclose(df.initial_D,df.d) and np.allclose(df.initial_q,1-df.d-.2*df.mechanism.eq('H'))
assert np.allclose(df.w_mean,2.5*df.q_mean-df.loss_mean)
mpl.rcParams.update({'font.family':['Times New Roman','Arial'],'svg.fonttype':'none','ps.fonttype':42,'mathtext.fontset':'stix','pdf.fonttype':42,'font.size':10,'axes.linewidth':.6})
fig,axes=plt.subplots(2,3,figsize=(7.2,4.7))
fig.subplots_adjust(left=.085,right=.986,bottom=.11,top=.824,hspace=.31,wspace=.25)
stats=[]
for col,(fine,g) in enumerate([(.5,.5),(.5,1.),(1.,1.)]):
 a=df[(df.f==fine)&((df.gamma==g)|(df.mechanism=='H'))]
 assert len(a)==140 and a.groupby(['mechanism','d']).seed.apply(lambda x: sorted(x)==list(range(3101,3111))).all()
 h,p=[a[a.mechanism==m].set_index(['d','seed']).sort_index() for m in 'HP']
 delta=h[['q_mean','w_mean']]-p[['q_mean','w_mean']]
 win=(delta>0).all(axis=1).groupby(level=0).sum()
 summary=pd.DataFrame(dict(f=fine,gamma=g,both=win))
 for name,t in [('H',h),('P',p),('diff',delta)]:
  for k in ('q','w'):
   vals=t[k+'_mean'].groupby(level=0)
   summary[k+name]=vals.mean()
   summary[k+name+'_se']=vals.sem()
 stats.append(summary)
 for row,k in enumerate(['q','w']):
  ax=axes[row,col]
  ax.set_xlim(.062,.738)
  ax.set_ylim((-.08,1.10) if not row else (-.20,2.75))
  ax.set_yticks(np.linspace(0,2.5 if row else 1,6))
  ax.set_xticks(np.arange(.1,.71,.1))
  ax.tick_params(length=3,pad=3)
  ax.grid(axis='y',lw=.45,color='#dfe3ea')
  ax.set_axisbelow(True)
  ax.text(-.13,1.05,'abcdef'[row*3+col],fontweight='bold',transform=ax.transAxes,fontsize=12)
  if not row:ax.set_title(rf'$f={fine:.1f},\ \gamma={g:.1f}$',pad=7,fontsize=12)
  if col==0:ax.set_ylabel([r'Mean contributor fraction $q$',r'Mean net payoff $w$'][row],fontsize=11)
  if row:ax.set_xlabel(r'Initial defector fraction $d_0$',fontsize=11)
  for j,m in enumerate(['H','P']):
   x=summary.index
   c=['#22589b','#b94919'][j]
   v=summary[k+m]
   ax.errorbar(x,v,yerr=summary[k+m+'_se'],fmt='none',ecolor=c,elinewidth=1,capsize=2.5,capthick=.9,zorder=2)
   ax.plot(x,v,ls=['-','--'][j],color=c,lw=1.45,marker=['o','s'][j],ms=[6.4,3.5][j],mew=[1.25,.6][j],mfc=['white',c][j],zorder=4+j,label=['Mercenary punishment (H)','Peer punishment (P)'][j])
   assert (v-summary[k+m+'_se']>=ax.get_ylim()[0]).all() and (v+summary[k+m+'_se']<=ax.get_ylim()[1]).all()
out=pd.concat(stats)
out.to_csv(root/'summary.csv')
print(out[['f','gamma','qH','qP','wH','wP','wdiff_se','both']].round(3))
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1),ncol=2,frameon=False,fontsize=11,handlelength=2.6,columnspacing=3)
fig.savefig(root/'Fig8.pdf')
fig.savefig(root/'Fig8.png',dpi=300)
fig.savefig(root/'Fig8.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})

