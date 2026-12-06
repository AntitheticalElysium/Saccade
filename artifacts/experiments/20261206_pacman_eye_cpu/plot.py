"""Plot fixation distributions and factual target coverage without game artwork."""

import argparse
import json

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

from .measure import RUN


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-label",default="Pac-Man")
    args=parser.parse_args()
    summaries=json.loads((RUN/"common_history.json").read_text())
    variants={"uniform":"Uniform", "craftax_current_candidate":"Transferred candidate",
              "craftax_49_4":"Transferred long fit", "pacman_refit_same_recipe":"Pac-Man refit"}
    with np.load(RUN/"fixation_distributions.npz",allow_pickle=False) as tape:
        heat={k:100*tape[k].mean(0) for k in variants}
    fig=plt.figure(figsize=(11.5,6.8),dpi=160,layout="constrained",facecolor="#fbfaf7")
    fractions=fig.add_gridspec(2,4,height_ratios=[1.0,.88])
    ceiling=max(v.max() for v in heat.values())
    for i,(k,title) in enumerate(variants.items()):
        ax=fig.add_subplot(fractions[0,i])
        image=ax.imshow(heat[k],cmap="magma",origin="upper",vmin=0,vmax=ceiling,interpolation="nearest")
        ax.set_title(title,fontsize=11)
        ax.set_xticks(range(7),range(1,8));ax.set_yticks(range(7),range(1,8))
        ax.tick_params(length=0,labelsize=8)
        ax.set_xlabel("Window column",fontsize=9)
        if i==0:
            ax.set_ylabel("Window row",fontsize=9)
        else:
            ax.set_yticklabels([])
    bar=fig.colorbar(image,ax=fig.axes,shrink=.7,pad=.02)
    bar.set_label("Mean fixation probability (%)",fontsize=9)
    ax=fig.add_subplot(fractions[1,:])
    metrics={"player":"Player", "ghost":"Any ghost", "nearby_ghost":"Nearby ghost", "score_hud":"Score counters"}
    x=np.arange(len(metrics))
    palette=("#96adb8","#dd8255","#a77ca8","#4564af")
    for i,(name,title) in enumerate(variants.items()):
        values=[100*summaries["arms"][name]["fixations"][k]["coverage"] for k in metrics]
        ax.bar(x+(.19*(i-1.5)),values,.18,color=palette[i],label=title)
    ax.set_xticks(x,list(metrics.values()),fontsize=9)
    ax.set_ylabel("Probability inside the crop (%)",fontsize=9)
    ax.set_ylim(0,100)
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="upper left",frameon=False,ncols=4,fontsize=8)
    fig.suptitle(f"Where the eye looks on held-out {args.world_label} observations",fontsize=16,weight="bold")
    fig.savefig(RUN/"fixations.png",facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
