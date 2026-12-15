"""Render a middle-ranked tracking clip with the actual policy footprints."""
import importlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

T = importlib.import_module("artifacts.experiments.20261203_predictive_look.track")
OUT = T.OUT


def draw():
    with np.load(OUT/"tracking_policies.npz") as data:
        baseline,candidate=[data[k] for k in ("chooser","joint_120501")]
    labels,episodes,*_=T.E.readout_panel(None,False)
    goals,_=T.positions(labels)
    put=lambda k:np.concatenate([goals[i][k] for i in (0,2)],2)
    visible,world,cell=put("visible"),put("world"),put("delta")
    cover=put("cover")
    step=abs(np.diff(world,axis=1)).sum(-1)
    after=(candidate[:,1:,None]*cover[:,1:]).sum(-1)
    before=(baseline[:,1:,None]*cover[:,1:]).sum(-1)
    leaving=(baseline[:,:-1,None]*(cover[:,:-1]&~cover[:,1:])).sum(-1)
    valid=visible[:,:-1]&visible[:,1:]&(step==1)&(np.diff(T.TIMES)==1)[None,:,None]
    choices=[]
    for ep in range(len(episodes)):
        for j in range(0,len(T.TIMES),16):
            sl=slice(j,j+15)
            ok=valid[ep,sl]
            weight=leaving[ep,sl]*ok
            if ok.sum()>=3 and weight.sum()>.1:
                change=(weight*(after[ep,sl]-before[ep,sl])).sum()/weight.sum()
                choices.append((float(change),ep,j))
    choices.sort()
    _,ep,j=choices[len(choices)//2]
    opportunity=leaving[ep,j:j+15]*valid[ep,j:j+15]
    pair,slot=np.unravel_index(opportunity.argmax(),opportunity.shape)
    start=max(j,min(j+pair-1,j+11))
    frames=T.D.frames_of(episodes[ep],int(T.TIMES[start]),int(T.TIMES[start+4]))
    fig,axs=plt.subplots(2,5,figsize=(9,3.9),layout="constrained")
    names=("Previous chooser","Joint scorer")
    colors=("#ffc857","#55ded7")
    for r,(p,name,color) in enumerate(zip((baseline,candidate),names,colors)):
        for c in range(5):
            ax=axs[r,c]
            ax.imshow(frames[c],interpolation="nearest")
            f=start+c
            win=p[ep,f].argmax()
            row,col=T.C.CENTRES[win].tolist()
            ax.add_patch(Rectangle(((col-1)*7-.5,(row-1)*7-.5),21,21,fill=False,color=color,lw=2))
            if visible[ep,f,slot]:
                y,x=cell[ep,f,slot]+np.array([3,4])
                ax.scatter(x*7+3,y*7+3,facecolors="none",edgecolors="white",s=45,lw=1)
                prob=float(p[ep,f]@cover[ep,f,slot])
                ax.text(.025,.975,f"{prob:.0%}",color="white",transform=ax.transAxes,va="top",
                        bbox=dict(facecolor="black",alpha=.65,pad=2,edgecolor="none"))
            ax.set(xticks=[],yticks=[])
            if r==0:
                ax.set_title(f"Frame {T.TIMES[f]}")
            if c==0:
                ax.set_ylabel(name)
    fig.suptitle("Highest-probability looks and chance of covering the marked hostile")
    fig.savefig(OUT/"following_example.png",dpi=150)
    print("median clip",ep,int(T.TIMES[j]),"display",T.TIMES[start:start+5].tolist(),
          "clip candidates",len(choices))


if __name__=="__main__":
    draw()
