"""Independent hidden-relationship judge. Never imported by learning.

Score point pairs explicitly, not by comparing the agent's chosen matches to themselves.
A matched sensory intervention is generated using only recordings and the historical
visibility census. The selection is locked before reading a learned response.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
import sys, json, hashlib
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"20261229_spatial_learning"))
import physical29 as J
import metrics17 as score


def cohorts(g,j):
    q,who,s,cell,cut,dist,hit,pix,ego=J.items(g,j)
    last={(int(t),*w):i for i,(t,w) in enumerate(zip(cut,who))}
    keep=[i for i in last.values() if s[i,0]!=s[i,1]]
    q,who,s,cell,cut,dist,hit=[a[keep] for a in (q,who,s,cell,cut,dist,hit)]
    assert len(q)>0 and np.all((s<cut[:,None])&(q[:,None]>s))
    path,depth=J.raw(g)
    path=path[j]
    xyz=J.RAYS[cell]*depth[j,s,cell,None]
    endpoints=path[s,:2]+J.turn(path[s,2],xyz[...,:2])
    gap=J.norm(endpoints[:,0]-endpoints[:,1])
    assert all(not pix[l:r+1,w].any() for l,r,w in zip(cut,q,who))
    gold=score.relative(path[s],path[q,None])
    assert np.allclose(score.distance(xyz,gold),gap,atol=2.e-5)
    return dict(q=q,who=who,s=s,cell=cell,cut=cut,centres=dist,both=hit.all(1),points=gap,local=xyz)


def informative(g,j,base):
    """Choose windows of visual contact with locations visited earlier than the first report.
    The query itself, both selected objects, and the first frame of absence are excluded.
    Test on one pair per maze. Select on available contrast, never on estimation error."""
    path,depth=J.raw(g)
    path,depth=path[j],depth[j]
    pix=J.survey(g)["all_counts"][j]
    local=J.RAYS*depth[...,None]
    world=np.concatenate([J.turn(path[:,None,2],local[...,:2])+path[:,None,:2],local[...,2:]],axis=-1)
    usable=(depth>0.1)&(depth<25.)
    choices=[]
    for i,(cut,q,s,who,both) in enumerate(zip(base["cut"],base["q"],base["s"],base["who"],base["both"])):
        if abs(s[0]-s[1])<32 or min(s)<16 or not both:
            continue
        old=(np.arange(len(path))<min(s))&~pix[:,who].any(-1)
        if not old.any():
            continue
        tree=cKDTree(world[old][usable[old]])
        start=np.arange(cut+1,q-7)
        if len(start)<30:
            continue
        contact=tree.query(world[cut+1:q],distance_upper_bound=.25)[0]<.25
        # Fractions of a screen, not the count of all matches of one point.
        frac=(contact&usable[cut+1:q]).mean(1)
        width=8
        overlap=np.convolve(frac,np.ones(width)/width,mode="valid")
        assert len(start)==len(overlap)
        # Each early interval and control span is 8 consecutive frames within the same absence.
        a,b=np.triu_indices(len(start),k=width)
        time=np.abs(a-b)
        mask=time<=min(64,len(start))
        a,b=a[mask],b[mask]
        gain=np.abs(overlap[a]-overlap[b])
        if len(gain)==0:
            continue
        n=gain.argmax()
        ix,iy=sorted((a[n],b[n]),key=lambda l:-overlap[l])
        choices.append((float(gain[n]),i,int(start[ix]),int(start[iy]),float(overlap[ix]),float(overlap[iy])))
    if not choices:
        return None
    gain,i,a,b,h,l=max(choices)
    return dict(case=i,active=a,control=b,length=8,gain=gain,high=h,low=l)


def main():
    groups=np.load(J.ELIGIBLE)["groups"]
    values={}
    totals=[]
    for g,j in groups.astype(int):
        base=cohorts(g,j)
        entry=informative(g,j,base)
        values[f"{g}_{j}"]=entry
        totals.append([len(base["q"]),int(base["both"].sum())])
    real=[z for z in values.values() if z and z["gain"]>=.1]
    info=dict(mazes=len(values),count=int(np.sum(totals,0)[0]),identified=int(np.sum(totals,0)[1]),active=len(real),
              average_high=float(np.mean([z["high"] for z in real])),average_low=float(np.mean([z["low"] for z in real])),
              active_earlier=sum(z["active"]<z["control"] for z in real))
    print(info)
    sources=[Path(__file__),Path(J.__file__),J.ELIGIBLE]
    fixed=dict(summary=info,selection=values,minimum_contrast=.1,sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (HERE/"intervention.json").write_text(json.dumps(fixed,indent=2)+"\n")


if __name__=="__main__":
    main()
