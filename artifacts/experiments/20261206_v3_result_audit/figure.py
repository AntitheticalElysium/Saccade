"""Plot the distinction between correct steering now and later path proximity."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/saccade-v3-result-mpl")
from pathlib import Path
import json

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np

from .pairing import A,ACTIONS,PANEL,V3,SCORE


def main():
    panel=json.loads(PANEL.read_text())
    _,truth=SCORE.starts_and_targets(panel,ACTIONS)
    tapes={v:np.load(V3/f"sealed_{v}_ckpt_10.npz") for v in ("v2","v3")}
    fig,axes=plt.subplots(2,2,figsize=(8,5),layout="constrained",sharex=True,sharey=True)
    x=np.arange(1,panel["horizon"]+1)
    for arm,ax in zip(ACTIONS,axes.ravel()):
        for mode,color in (("v2","#24629b"),("v3","#bf592a")):
            err=SCORE.norm(SCORE.delta(tapes[mode][arm],truth[arm][:,:,:2]))
            ax.plot(x,100*(err<=8).mean(0),label=mode,color=color,lw=2)
        ax.set_title({"turn":"Turn now","straight":"Continue straight","release":"Release key","late":"Press turn one frame late"}[arm])
        ax.set_ylim(0,100)
        ax.set_xticks([1,5,10,16])
        ax.set_yticks([0,25,50,75,100])
        ax.grid(alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    for ax in axes[:,0]:
        ax.set_ylabel("Within 8 px (%)")
    for ax in axes[-1,:]:
        ax.set_xlabel("Dream frame")
    axes[0,0].legend(frameon=False)
    fig.suptitle("V3 follows some later paths more closely")
    fig.savefig(A/"sealed_paths.png",dpi=160)


if __name__=="__main__":
    main()
