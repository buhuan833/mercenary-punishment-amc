import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--two-regimes", action="store_true", help="Compare H and P without insets")
two_regimes = parser.parse_args().two_regimes
stem = "Fig1_H_vs_P_cumulative" if two_regimes else "Fig1_zoom"

root = Path(__file__).resolve().parent
runs = pd.read_csv(root / "sweep.csv")
assert runs.run_id.nunique() == len(runs) == 80
for key, value in dict(L=100, total=30000, burn=15000, f=.5, m=.8, r=3.5).items():
    assert runs[key].eq(value).all()
for _, group in runs.groupby(["mechanism", "gamma"]):
    assert sorted(group.seed) == list(range(401,411))
    for row in group.itertuples():
        ts = pd.read_csv(root / row.path / "timeseries.csv")
        assert ts.time_mcs.iloc[-1] == 30000
        assert np.isclose(ts.cumulative_system_loss.iloc[-1], row.cumulative_system_loss)
        assert np.isclose(ts.cumulative_loss.iloc[-1] * 5 * row.L**2, row.cumulative_system_loss)
        late = ts[ts.time_mcs > 15000]
        assert np.array_equal(late.time_mcs, np.arange(15100,30001,100))
        assert np.allclose(late[["q","welfare","loss_total"]].mean(),
                           [row.q_mean,row.w_mean,row.loss_mean])

x = np.sort(runs.gamma.unique())
assert len(x)==7
fixed = runs[runs.mechanism=="H"]
data = pd.concat([runs[runs.mechanism!="H"]]+[fixed.assign(gamma=g) for g in x])
means = data.groupby(["gamma","mechanism"])[["q_mean","w_mean","loss_mean","cumulative_system_loss"]].mean()
pay = data.pivot(index=["gamma","seed"],columns="mechanism",values="w_mean")
delta = (pay.H-pay.P).unstack()
assert delta.shape==(7,10) and delta.notna().all().all()
plt.rcParams.update({"font.family":"Arial","font.size":9,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7})
fig, axes = plt.subplots(2,2,figsize=(7.7,5.95))
fig.subplots_adjust(left=.10,right=.978,top=.866,bottom=.12,hspace=.46,wspace=.30)
styles = {"H":("#22589b","o","-"),"P":("#b94919","s","-"),"HP":("#078577","D","--")}
if two_regimes:
    del styles["HP"]
loss_panel = ("loss_mean", r"System loss, $\ell$", (-.03,.60))
if two_regimes:
    loss_panel = ("cumulative_system_loss", r"Cumulative system loss, $\mathcal{L}(T)$", (1e4, 2e9))
    axes[1,0].set_yscale("log")
    axes[1,0].set_yticks(10.0 ** np.arange(4, 10))
panels = [("q_mean", "Contributor fraction, $q$", (-.055,1.08)),
          ("w_mean", "Net payoff, $w$", (-.14,2.72)), loss_panel]
for ax, (metric, label, limits) in zip(axes.flat, panels):
    for name,(color,marker,style) in styles.items():
        y = means[metric].unstack()[name]
        ax.plot(x,y,color=color,ls=style,lw=1.35,marker=marker,ms=(4.5 if two_regimes else 6) if name=="H" else 3.6,
                mfc="white" if name=="H" else color,label=name)
    ax.set_ylabel(label)
    ax.set_ylim(limits)

# Show the original H and HP means on an expanded vertical scale.
zoom_specs = [
    ("q_mean", [.51, .57, .46, .34], [.3410, .3415, .3420]),
    ("w_mean", [.51, .57, .46, .34], [.325, .327, .329]),
    ("loss_mean", [.46, .31, .51, .34], [.5262, .5267, .5272]),
]
if two_regimes:
    zoom_specs = []
for parent, (metric, bounds, ticks) in zip(axes.flat, zoom_specs):
    inset = parent.inset_axes(bounds)
    inset.set_facecolor("#f5f8fa")
    for name in ("H", "HP"):
        color, marker, style = styles[name]
        inset.plot(x, means[metric].unstack()[name], color=color,
                   linestyle=style, linewidth=1, marker=marker, markersize=3,
                   markerfacecolor="white" if name == "H" else color)
    inset.set_xlim(.205, 1.045)
    inset.set_xticks([.25, .5, .75, 1], ["0.25", "0.5", "0.75", "1"])
    inset.set_yticks(ticks)
    inset.margins(y=.16)
    inset.tick_params(labelsize=7, length=2, pad=2)
    inset.set_title(r"H and HP vs. $\gamma$ (zoom)", fontsize=7.5, pad=3)
    for spine in inset.spines.values():
        spine.set_color("#73818c")
        spine.set_linewidth(.55)
ax=axes[1,1]
ax.axhline(0,color=".45",lw=.8,ls="--")
ax.plot(x,delta.mean(axis=1),color="#503b78",marker="o",ms=4,lw=1.5)
ax.set_ylim(-2.55,.85)
ax.set_ylabel("Net payoff difference, $w_H-w_P$")
ax.text(.97,.93,"H higher",ha="right",va="top",transform=ax.transAxes,fontsize=8)
ax.text(.97,.09,"P higher",ha="right",transform=ax.transAxes,fontsize=8)
for tag,ax in zip("abcd",axes.flat):
    ax.set_xticks(x,[str(g).rstrip("0").rstrip(".") for g in x])
    ax.tick_params(labelsize=8,length=3)
    ax.set_xlim(.205,1.045)
    ax.grid(axis="y",alpha=.16,lw=.55)
    ax.set_axisbelow(True)
    ax.text(-.18,1.04,tag,transform=ax.transAxes,fontweight="bold",fontsize=11)
for ax in axes[1]:
    ax.set_xlabel("Peer enforcement cost, $\\gamma$")
handles,_=axes[0,0].get_legend_handles_labels()
labels = {"H": "Mercenary (H)", "P": "Peer (P)", "HP": "Mixed (HP)"}
fig.legend(handles, [labels[key] for key in styles], loc="upper center",
           ncol=len(styles), frameon=False)
fig.savefig(root / f"{stem}.pdf")
fig.savefig(root / f"{stem}.png", dpi=600)
fig.savefig(root / "qa" / f"{stem}_preview.png", dpi=145)
