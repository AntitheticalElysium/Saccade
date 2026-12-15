"""Static figures of verified saved readings; no new evaluation or fitting."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P=Path(__file__).resolve().parent
r=json.loads((P/"analysis.json").read_text())
fig,ax=plt.subplots(figsize=(10,6.5))
keys=[("drink/appearance","Drink: absent → 1"),("wood/appearance","Wood: absent → 1"),
      ("drink/increment","Drink: existing amount + 1"),("wood/increment","Wood: existing amount + 1"),
      ("table/all","Table placement")]
labels=[];y=0
for key,title in keys:
    for cp,short in (("base","Before"),("guided_1500","After")):
        d=r["classes"]["guided/"+key][cp];counts=d["counts"];left=0
        for name,color in (("success","#208365"),("copy","#718096"),("other","#d78c3d"),("unknown","#d6dbe1")):
            v=100*counts[name]/d["n_samples"]
            ax.barh(y,v,left=left,color=color,height=.7,label=name if y==0 else None)
            if v>=5:ax.text(left+v/2,y,f"{v:.0f}%",ha="center",va="center",fontsize=9,color="white" if name!="unknown" else "#25304a")
            left+=v
        labels.append(f"{title} — {short}");y+=1
    y+=.35
ys=[];y=0
for _ in keys:ys.extend([y,y+1]);y+=2.35
ax.set_yticks(ys,labels);ax.invert_yaxis();ax.set_xlim(0,100)
ax.set_xlabel("% of eligible generated samples (same input population)")
ax.set_title("M0.5: more new icons, but precise consequences remain unreliable",loc="left",weight="bold",pad=15)
handles,ls=ax.get_legend_handles_labels()
ax.legend(handles,["Exact target read","Previous value copied","Another value read","Unreadable"],loc="upper center",bbox_to_anchor=(.5,-.12),ncol=4,frameon=False)
ax.spines[["top","right","left"]].set_visible(False)
fig.text(.02,.015,"Checkpoint 10 vs guided update 1,500. Token-reader outcomes; generated-token semantics remain a measurement limitation.",fontsize=8)
fig.tight_layout(rect=(0,.065,1,1))
fig.savefig(P/"outcomes.png",dpi=160);fig.savefig(P/"outcomes.pdf")
