import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from matplotlib.ticker import FormatStrFormatter,AutoMinorLocator
from pathlib import Path
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'rf51_means.csv')
mpl.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','pdf.fonttype':42,'axes.linewidth':.45,'font.size':7})
fig=plt.figure(figsize=(7.75,6.27))
for k in range(4):
 i,j=divmod(k,2)
 x,y=76+366*j,371-318*i
 def box(x,y,w,h):return [x/775,y/627,w/775,h/627]
 ax=fig.add_axes(box(x,y,235,235))
 g=[.5,1.][i]
 z=d[d.gamma==g].pivot(index="r",columns="f",values=['delta_q_mean','delta_w_mean'][j])
 assert z.shape==(51,51) and np.isfinite(z.values).all()
 r,f=np.mgrid[1:4:501j,0:3:501j]
 v=RegularGridInterpolator((z.index,z.columns),z.values)((r,f))
 lo,hi,ticks=[(-1,.4,[-1,-.8,-.6,-.4,-.2,0,.2,.4]),(-3.2,.6,[-3.2,-2.4,-1.6,-.8,0,.6])][j]
 vals=d[['delta_q_mean','delta_w_mean'][j]]
 lo=min(lo,np.floor(vals.min()*10)/10)
 hi=max(hi,np.ceil(vals.max()*10)/10)
 ticks=np.unique([lo,*ticks[1:-1],hi])
 im=ax.imshow(v.T,extent=(1,4,0,3),origin='lower',cmap='jet',vmin=lo,vmax=hi,interpolation='none')
 ax.set(xticks=[1,2,3,4],yticks=[0,1,2,3])
 for axis in [ax.xaxis,ax.yaxis]:
  axis.set_major_formatter(FormatStrFormatter('%.1f'));axis.set_minor_locator(AutoMinorLocator(2))
 ax.tick_params(length=2,width=.45,pad=1.5,labelsize=6)
 ax.tick_params(which='minor',length=1.3,width=.4)
 ax.set_title([r'$\Delta q$',r'$\Delta w$'][j],fontsize=9,pad=2)
 ax.set_xlabel('$r$',labelpad=0,fontsize=9)
 ax.set_ylabel('$f$',labelpad=1,fontsize=9)
 cb=fig.colorbar(im,cax=fig.add_axes(box(x+251,y,12,235)),ticks=ticks,format='%.1f')
 cb.ax.tick_params(length=2,width=.4,pad=1.5,labelsize=6)
 fig.text((x+125)/775,(y-38)/627,rf'({"abcd"[k]})  $\gamma={g:.1f}$',ha='center',va='center',fontsize=10)
fig.savefig(root/'Fig5_rf51.png',dpi=145)
fig.savefig(root/'Fig5_rf51.pdf',dpi=450)
