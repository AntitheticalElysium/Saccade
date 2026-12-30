"""Reproduce every lookup's draw shape with the pilot's original generators. No model, data or optimizer."""
from startup import *
from world17 import dice
import drawing
import math


@torch.no_grad()
def validate():
    cfg=cfg17()
    n=cfg["ap17"]["per_frame"]
    b=cfg["data"]["streams"]//cfg["data"]["accumulate_at_64"]
    m=cfg["ap17"]["old_frames"]
    assert (b,m,T,n)==(2,128,64,10)
    bad=[]
    steps=[]
    results=[]
    changes=0
    # The same arithmetic as the original sample(), with no out-of-range indexing.
    for k in range(2500):
        for j in range(8):
            gen=dice(57000013+61*k+j+302)
            _=torch.rand((b,m),device=DEV,generator=gen)
            for size in (m,T):
                u=torch.rand((b,size,n),device=DEV,generator=gen)
                old=((u+ids(n,u))*81/n).long()
                results.append(old.flatten())
            steps.append((k+1,j))
        if (k+1)%50==0:
            x=torch.cat(results).view(len(steps),b*(m+T)*n)
            new=x.clamp_max(80)
            for i,index in torch.nonzero(x>80).cpu().tolist():
                step,lane=steps[i]
                bad.append([step,lane,"old" if index<b*m*n else "fresh",index if index<b*m*n else index-b*m*n,int(x[i,index])])
            assert (new>=0).all() and (new<81).all()
            changes+=int((new!=x).sum())
            steps,results=[],[]
    summary=dict(invalid=bad,draws=2500*8*b*(m+T)*n,changes=changes,valid_changes=changes-len(bad))
    print(summary)
    assert bad[0][0]==529 and bad[0][2]=="fresh" and all(o[-1]==81 for o in bad)
    assert changes==len(bad)
    save("sampler",summary)


if __name__=="__main__":
    assert GPU
    validate()
