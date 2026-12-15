"""Plot deployment effects and the influence of coupling on extreme scores."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .paired import OUT


def main():
    data=json.loads((OUT/"eye_mechanism.json").read_text())
    fig,axs=plt.subplots(1,3,figsize=(14,4.2),layout="constrained")
    groups=["fixed40","fixed80","learned"]
    names=["40%","80%","100%"]
    x=np.array([40,80,100])
    for ax,k,title in zip(axs[:2],("visual","nonzero"),("Future visual prediction","Nonzero-reward prediction")):
        for group,off,color,marker in (("natural",-1.1,"#196147","o"),("ending",1.1,"#87502d","s")):
            rows=[data[group]["results"][p] for p in groups]
            vals=[r[k] if k=="visual" else r["reward"][k] for r in rows]
            mean=np.asarray([v["mean"] for v in vals]); ci=np.array([v["ci"] for v in vals]).T
            ax.errorbar(x+off,mean,yerr=[mean-ci[0],ci[1]-mean],color=color,fmt=marker+"-",capsize=3,label={"ending":"Near episode end","natural":"Ordinary play"}[group])
        ax.axhline(0,lw=.8,color="#555");ax.set_xticks(x,names);ax.set_title(title)
        ax.set_xlabel("Learned fraction of fixations")
    axs[0].set_ylabel("Gain over uniform (nats / RGB value)")
    axs[1].set_ylabel("Gain over uniform (nats / event)")
    axs[0].legend(frameon=False,fontsize=9)
    ax=axs[-1]
    ctrl=data["ending"]["results"]["random_control"]
    for key,label,marker,color in (("published","Shared exploration draws","o","#96402d"),("independent","Independent uniform baseline","s","#315581")):
        counts=[np.mean(ctrl[key][p]["loss"]) for p in groups]
        ax.plot(x,counts,marker+"-",label=label,color=color)
    ax.set_xticks(x,names);ax.set_xlabel("Learned fraction of fixations");ax.set_ylabel("Losses >1 nat per 2,192 reward events")
    ax.set_title("Large losses near episode end");ax.legend(frameon=False,fontsize=8)
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.15)
    fig.suptitle("Craftax gaze on identical held-out episodes",fontsize=15,fontweight="semibold")
    fig.savefig(OUT/"gaze_interventions_20261210.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
