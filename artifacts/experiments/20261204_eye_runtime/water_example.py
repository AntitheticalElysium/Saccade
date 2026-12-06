"""Show a middle-ranked tile-reacquisition case from the behavior panel."""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

B=importlib.import_module("artifacts.experiments.20261204_eye_runtime.behavior")


def main():
    z=B.A.read_shared()
    land,nxt,common,got=B.follow_data(z)
    arms=z["names"].tolist()
    old,eye=[arms.index(k) for k in ("chooser","joint_a")]
    coords=np.argwhere(common&(land==3))
    changes=(got[:,:,eye]-got[:,:,old])[tuple(coords.T)]
    e,t,c=coords[np.argsort(changes)[len(coords)//2]]
    actual=int(z["start"][e]+t)
    eps,_,_,_=B.A.R.panel(None,"natural")
    ep=eps[e]
    assert tuple(z["sources"][e])==(ep.shard,ep.slot)
    frames=B.A.R.D.frames_of(ep,actual,actual+1)
    previous=int(z["look"][e,t,old])
    next_=z["policy"][e,t+1]
    focus=int(nxt[e,t,c])
    items=[
        (frames[0],previous,c,"Previous sampled look"),
        (frames[1],int(next_[old].argmax()),focus,f"Chooser  {got[e,t,old,c]:.0%}"),
        (frames[1],int(next_[eye].argmax()),focus,f"Learned eye  {got[e,t,eye,c]:.0%}"),
    ]
    fig,axes=plt.subplots(1,3,figsize=(7.7,3),layout="constrained")
    for i,(image,win,cell,label) in enumerate(items):
        panel=axes[i]
        row,col=B.A.R.C.CENTRES[win].tolist()
        panel.imshow(image,interpolation="nearest")
        panel.add_patch(Rectangle(((col-1)*7-.5,(row-1)*7-.5),21,21,
                                  fill=False,lw=2,color="#f0bd57" if i<2 else "#44ddd6"))
        panel.scatter((cell%9)*7+3,(cell//9)*7+3,s=80,
                      facecolors="none",edgecolors="white",lw=1.5)
        panel.set(title=label,xticks=[],yticks=[])
    fig.suptitle("Chance of covering the same water tile after a camera move")
    fig.savefig(B.OUT/"water_reacquisition.png",dpi=160)
    print("middle-ranked tile event",int(e),actual,int(c),focus,float(changes[np.argsort(changes)[len(coords)//2]]))


if __name__=="__main__":
    main()
