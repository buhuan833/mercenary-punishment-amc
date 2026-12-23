"""Illustrative P cluster in an otherwise all-D periodic lattice."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

root = Path(__file__).resolve().parent

from pgg_loss.config import Model, D, P
from pgg_loss.lattice import groups, encode
from pgg_loss.model import tables

grid = np.full((100,100), D, dtype=np.int8)
grid[49:52,49:52] = P
sites = groups(100)
codes = encode(grid.ravel(), sites)
window = np.s_[47:54,47:54]
peer = grid[window] == P
matrices = []
for gamma in (.25, 1.0):
    model = Model(r=3.5, c=1., f=.5, m=.8, gamma=gamma, b=.3)
    pay = tables(model).payoffs[codes[sites], grid.ravel()[:,None]].sum(axis=1)
    shown = pay.reshape(grid.shape)[window]
    # Check each cell independently by counting contributors across its five groups.
    counts = (grid.ravel()[sites]==P).sum(axis=1)
    total = counts[sites].sum(axis=1).reshape(grid.shape)[window]
    expected = np.where(peer, .7*total-5-gamma*(25-total), .2*total)
    assert np.allclose(shown, expected)
    matrices.append(np.round(shown, 2))
    print(gamma, matrices[-1])

plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","pdf.fonttype":42})
colors={True:"#a7b8df",False:"white"}
width,height=7.4,6.2
fig=plt.figure(figsize=(width,height))
def panel(x,y,cell,grid,tag,pay=None):
    n=len(grid)
    ax=fig.add_axes([x/width,y/height,n*cell/width,n*cell/height])
    ax.set(xlim=(0,n),ylim=(n,0),aspect="equal",xticks=[],yticks=[])
    for (i,j),s in np.ndenumerate(grid):
        ax.add_patch(Rectangle((j,i),1,1,facecolor=colors[s],edgecolor=colors[s],lw=.15))
        if pay is not None:
            value=f"{pay[i,j]:.2f}".replace("-","−")
            ax.text(j+.5,i+.5,value,ha="center",va="center",fontsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(.55)
        spine.set_color("#bcbcbc")
    ax.set_xlabel(f"({tag})",fontsize=11,labelpad=6)
panel(2.93,4.52,.22,peer,"a")
for k,pay in enumerate(matrices):
    panel([.10,3.80][k],.60,.5,peer,"bc"[k],pay)
fig.legend(handles=[Patch(facecolor=colors[k],edgecolor="#aaaaaa",lw=.5,label=t)
    for k,t in [(True,"Peer punisher (P)"),(False,"Defector (D)")]],
    loc="lower center",ncol=2,frameon=False,fontsize=10,handlelength=1.1)
fig.savefig(root/"Fig3_cluster_layout.pdf")
fig.savefig(root/"Fig3_cluster_layout.png",dpi=600)
fig.savefig(root/"qa"/"Fig3_cluster_layout.png",dpi=145)
