"""Plot the episode-paired effects in the actual interior-window comparison."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).parent/"run"
current = json.loads((out/"cross.json").read_text())["natural"]
other = json.loads((out/"duration.json").read_text())["natural"]
arms = (("bootstrap40", "Bootstrap only, 40%"), ("warm40", "Uniform teaching, 40%"),
        ("fixed40","Direct 40%"),("to40","20 → 40%"),("fixed80","Direct 80%"),("ramp80","20 → 40 → 60 → 80%"))
fig, axes = plt.subplots(1,3,figsize=(12,5.4),sharey=True)
fig.subplots_adjust(left=.215,right=.98,bottom=.23,top=.70,wspace=.29)
for ax,(key,title) in zip(axes,(("visual","Future visual likelihood"),("nonzero","Nonzero reward likelihood"),
                                ("joint","All-step joint likelihood")),strict=True):
    ax.axvline(0, color="#364557",lw=1)
    for i,(arm,label) in enumerate(arms):
        if arm in current:
            value = current[arm]["reward"]["nonterminal_nonzero"] if key=="nonzero" else current[arm][key]
        else:
            value = other[arm][key]
        y=len(arms)-i-1
        color="#05766e" if arm=="fixed40" else "#415a74"
        ax.plot(np.multiply(value["ci"],1000),[y,y],linewidth=2,color=color)
        ax.scatter([1000*value["delta"]],[y],s=42,c=color,zorder=3)
    ax.set_yticks(range(len(arms)),[label for _,label in reversed(arms)])
    ax.set_title(title,fontsize=12,pad=10)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.grid(axis="x",alpha=.15)
    ax.set_ylim(-.6,len(arms)-.4)
fig.text(.03,.90,"Craftax gaze schedules against uniform acquisition",fontsize=17,weight="bold")
fig.text(.03,.806,"736 held-out episodes   ·   32 acquired looks per window   ·   95% episode intervals",fontsize=11)
fig.text(.03,.105,"Change in thousandths of a nat per RGB value or forecast target. Higher is better.",fontsize=10)
fig.text(.03,.047,"The joint score includes reward and continuation. The nonzero panel covers 1,537 events in 599 episodes.",fontsize=10)
fig.savefig(out/"schedule.png",dpi=155)
