from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

root=Path(__file__).resolve().parent
df=pd.read_csv(root/"spatial.csv").sort_values(["mechanism","gamma"])
colors=["#2366a5","#f1bf48","#c84146","#169775"]
names=["Cooperator (C)","Defector (D)","Mercenary punisher (H)","Peer punisher (P)"]
plt.rcParams.update({"font.family":"Arial","pdf.fonttype":42,"font.size":9})
fig,axes=plt.subplots(3,5,figsize=(8.5,5.65))
fig.subplots_adjust(left=.135,right=.986,top=.913,bottom=.098,wspace=.054,hspace=.18)
initial=[]
for i,row in enumerate(df.itertuples()):
    folder=root/row.path
    obs=pd.read_csv(folder/"timeseries.csv").set_index("time_mcs")
    for j,t in enumerate([0,10,50,100,10000]):
        ax=axes[i,j]
        grid=np.load(folder/f"grid_{t:08d}.npy")
        assert grid.shape==(100,100)
        assert np.allclose(np.bincount(grid.ravel(),minlength=4)/10000,obs.loc[t,["rho_C","rho_D","rho_H","rho_P"]])
        if j==0:
            initial.append(grid)
        ax.imshow(grid,cmap=ListedColormap(colors),vmin=-.5,vmax=3.5,interpolation="nearest")
        ax.set(xticks=[],yticks=[])
        for sp in ax.spines.values():
            sp.set_linewidth(.4)
            sp.set_color("#657181")
        if i==0:
            ax.set_title(f"$t = {t}$",pad=6,fontsize=10)
        if j==0:
            label=["(a)  H","(b)  P\n$\\gamma=0.25$","(c)  P\n$\\gamma=1$"][i]
            ax.text(-.1,.5,label,ha="right",va="center",transform=ax.transAxes,linespacing=1.6,fontsize=10)
        ax.text(.5,-.045,f"$q={obs.loc[t,'q']:.3f}$",ha="center",va="top",transform=ax.transAxes,fontsize=8)
assert np.array_equal(initial[1],initial[2])
assert np.array_equal(initial[0]==0,np.isin(initial[1],[0,3]))
fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)],ncol=4,loc="lower center",bbox_to_anchor=(.53,.004),frameon=False,handlelength=1.1)
fig.savefig(root/"Fig2_spatial.pdf",dpi=600)
fig.savefig(root/"Fig2_spatial.png",dpi=600)
fig.savefig(root/"qa"/"Fig2_spatial_preview.png",dpi=155)
