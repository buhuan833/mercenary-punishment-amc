"""Figure 4: fixed C/H/D configurations on the periodic lattice."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

root = Path(__file__).resolve().parent

from pgg_loss.config import Model, C, D, H
from pgg_loss.lattice import groups, encode
from pgg_loss.model import tables

model = Model(r=3.5, c=1., f=.5, m=.8, b=.3)
sites = groups(100)
lookup = tables(model).payoffs
window = np.s_[47:54,47:54]

def configuration(radius):
    grid = np.full((100,100), D, dtype=np.int8)
    grid[49-radius:52+radius, 49-radius:52+radius] = H
    grid[50-radius:51+radius, 50-radius:51+radius] = C
    state = grid.ravel()
    codes = encode(state,sites)
    pay = lookup[codes[sites], state[:,None]].sum(axis=1)
    nc = (state[sites] == C).sum(axis=1)
    nh = (state[sites] == H).sum(axis=1)
    share = np.divide(.3*nc,nh,out=np.zeros(len(nh)),where=nh>0)
    expected = .7*nc[sites].sum(axis=1)
    expected[state==C] -= 5 + .3*(nh[sites[state==C]]>0).sum(axis=1)
    expected[state==H] += share[sites[state==H]].sum(axis=1)-4
    expected[state==D] -= .5*nh[sites[state==D]].sum(axis=1)
    np.testing.assert_allclose(pay, expected, atol=1e-10)
    return grid[window], pay.reshape(grid.shape)[window]

plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","pdf.fonttype":42})
colors = {C:"#a7b8df",H:"#f0b3a9",D:"white"}
width,height=7.4,6.2
fig=plt.figure(figsize=(width,height))
def panel(x,y,cell,grid,tag,pay=None):
    n=len(grid)
    ax=fig.add_axes([x/width,y/height,n*cell/width,n*cell/height])
    ax.set(xlim=(0,n),ylim=(n,0),aspect="equal",xticks=[],yticks=[])
    for (i,j),s in np.ndenumerate(grid):
        ax.add_patch(Rectangle((j,i),1,1,facecolor=colors[s],edgecolor=colors[s],lw=.15))
        if pay is not None:
            value=f"{pay[i,j]:.3f}".replace("-","−")
            ax.text(j+.5,i+.5,value,ha="center",va="center",fontsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(.55)
        spine.set_color("#bcbcbc")
    ax.set_xlabel(f"({tag})",fontsize=11,labelpad=6)
for k in range(2):
    grid,pay=configuration(k)
    panel([2.27,3.59][k],4.52,.22,grid if k else grid[1:-1,1:-1],"ab"[k])
    panel([.10,3.80][k],.60,.5,grid,"cd"[k],pay)
fig.legend(handles=[Patch(facecolor=colors[k],edgecolor="#aaaaaa",lw=.5,label=t)
    for k,t in zip((C,H,D),["Cooperator (C)","Mercenary punisher (H)","Defector (D)"])],
    loc="lower center",ncol=3,frameon=False,fontsize=10,handlelength=1.1)
fig.savefig(root/"Fig4_CHD_layout.pdf")
fig.savefig(root/"Fig4_CHD_layout.png",dpi=600)
fig.savefig(root/"qa"/"Fig4_CHD_layout.png",dpi=145)
