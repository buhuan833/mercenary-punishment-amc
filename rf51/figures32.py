from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter,AutoMinorLocator
from scipy.interpolate import RegularGridInterpolator

from finish import aggregate
root=Path(__file__).resolve().parent
out=root/'section32'
out.mkdir(exist_ok=True)
d=aggregate(pd.read_csv(root/'results.csv'),51,range(401,411))
np.testing.assert_allclose(d,pd.read_csv(root/'rf51_means.csv'),atol=1e-10)
mpl.rcParams.update({'font.family':'Times New Roman','mathtext.fontset':'stix','pdf.fonttype':42,'axes.linewidth':.45,'font.size':7})
for number,metric,lo,hi,ticks in [(5,'q',0,1,np.linspace(0,1,6)),(6,'w',-.8,3,[-.8,0,.5,1,1.5,2,2.5,3])]:
 fig=plt.figure(figsize=(9.45,3.08))
 for k,(regime,g) in enumerate([('H',.5),('P',.5),('P',1.)]):
  x=35+315*k
  def rect(x,w):return [x/945,52/308,w/945,235/308]
  ax=fig.add_axes(rect(x,235))
  z=d[d.gamma==g].pivot(index='r',columns='f',values=metric+'_mean_'+regime)
  assert z.shape==(51,51) and z.values.min()>=lo-1e-9 and z.values.max()<=hi+1e-9
  r,f=np.mgrid[1:4:501j,0:3:501j]
  v=RegularGridInterpolator((z.index,z.columns),z.values)((r,f))
  np.testing.assert_allclose(v[::10,::10],z,atol=1e-10)
  im=ax.imshow(v.T,extent=(1,4,0,3),origin='lower',cmap='jet',vmin=lo,vmax=hi,interpolation='none')
  ax.set(xticks=[1,2,3,4],yticks=[0,1,2,3])
  for axis in [ax.xaxis,ax.yaxis]:
   axis.set_major_formatter(FormatStrFormatter('%.1f'));axis.set_minor_locator(AutoMinorLocator(2))
  ax.tick_params(length=2,width=.45,pad=1.5,labelsize=7)
  ax.tick_params(which='minor',length=1.3,width=.4)
  ax.set_title('Late mean '+('$q$' if number==5 else '$w$'),fontsize=9,pad=3)
  ax.set_xlabel('$r$',labelpad=0,fontsize=9)
  ax.set_ylabel('$f$',labelpad=1,fontsize=9)
  cb=fig.colorbar(im,cax=fig.add_axes(rect(x+246,11)),ticks=ticks,format='%.1f')
  cb.ax.tick_params(length=2,width=.4,pad=1.5,labelsize=7)
  lab=[r'(a) H, $m=0.8$',r'(b) P, $\gamma=0.5$',r'(c) P, $\gamma=1.0$'][k]
  fig.text((x+117.5)/945,12/308,lab,ha='center',va='center',fontsize=10)
 fig.savefig(out/f'Fig{number}.pdf',dpi=450)
 fig.savefig(out/f'Fig{number}.png',dpi=180)
 plt.close(fig)
for ext in ['png','pdf']:
 (out/('Fig7.'+ext)).write_bytes((root/('Fig5_rf51.'+ext)).read_bytes())
