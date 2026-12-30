"""The only boundary with unmodified recordings. Full geometry never goes to the network.

Labels refer to integrated *recorded increments*. They have their own tensor and history.
No resampling or choosing frames from the future of an observation.
"""
from startup import D, np, torch, SP, P, CAP, DEV, T, M, TR, F
from functools import lru_cache
import math
MODES={"clean":(0.,0.,0.),"good":(.02,.02,1.),"poor":(.05,.05,5.)}


def corrupt(d,mode,seed):
    if mode=="clean":
        return d.copy()
    # Same process as observation29.motion. Draws do not depend on the length travelled.
    s,n,h=MODES[mode]
    rng=np.random.default_rng(seed)
    a,b,c=rng.standard_normal(CAP),rng.standard_normal((CAP-1,2)),rng.standard_normal((CAP-1,1))
    step=d[1:].astype(np.float64)
    r=np.linalg.norm(step[:,:2],axis=-1,keepdims=True)
    segment=(np.cumsum(r)//20).astype(int)
    out=step.copy()
    out[:,:2]=step[:,:2]*(1+s*a[segment,None])+n*r*b[:len(r)]
    out[:,2:]+=np.radians(h)*np.sqrt(r/100)*c[:len(r)]
    return np.concatenate([np.zeros((1,3)),out]).astype("float32")


def reference(d):
    """Scorer only. Integrate in a local chart with arbitrary zero."""
    a=np.cumsum(d[...,2].astype(float),axis=-1)
    c,s=np.cos(a-d[...,2]),np.sin(a-d[...,2])
    f,l=d[...,0],d[...,1]
    return np.stack([np.cumsum(c*f-s*l,axis=-1),np.cumsum(s*f+c*l,axis=-1),a],-1).astype("float32")


def select_mode(seed,uid):
    return ("clean","good","poor")[int(np.random.default_rng([seed,uid,980]).integers(3))]


@lru_cache(maxsize=128)
def tapes(ep,uid,seed,mode):
    fields=D.episode_fields(ep)
    # Only the recorded incremental instrument is used here. No absolute pose.
    d=SP.motion(fields["geometry"]).numpy()
    assert len(d)==CAP and not d[0].any()
    if mode=="train":
        sample=[seed,uid,3]
        level=select_mode(seed,uid)
    else:
        sample=[28439,ep.shard,ep.slot]
        level=mode
    return corrupt(d,level,sample),reference(d),level


def boundary(raw,lookup,seed,mode):
    """lookup[world] = Episode, known by the stream driver. Return separate sensor and teaching streams."""
    no={k:v for k,v in raw.items() if k not in ("position","felt")}
    g=raw["position"]
    no["range"]=g[...,12:336].reshape(*g.shape[:2],81,4)[...,3].copy()
    no["felt"]=raw["felt"].copy()
    no["felt"][...,:3]=0
    # Student sees no clean counterpart, size of perturbation or quality tag.
    target=np.zeros((*g.shape[:2],3),np.float32)
    for i,row in enumerate(raw["world"]):
        for uid in np.unique(row):
            if uid==-1:
                continue
            take=row==uid
            d,y,_=tapes(lookup[int(uid)],int(uid),seed,mode)
            t=raw["ts"][i,take]
            no["felt"][i,take,:3]=d[t]
            target[i,take]=y[t]
    return no,target


class Walks:
    """A one-to-one wrapper around the unmodified stream order, including changes midway through a block."""
    def __init__(self,cfg,split):
        self.seed=cfg["ap17"]["instrument_seed"]
        self.eps=split["train"]
        self.src=D.Streams(self.eps,cfg["data"]["streams"],P,1,None,cfg["data"]["corpora"])

    def next(self):
        src=self.src
        lookup={}
        for w,h in zip(src.cur,src.hist):
            for j,u,*_ in h:
                lookup[u]=self.eps[j]
            lookup[w[1]]=self.eps[src.pools[0][w[0]][0]]
        raw=src.next(T)
        for h in src.hist:
            for j,u,*_ in h:
                lookup[u]=self.eps[j]
        return boundary(raw,lookup,self.seed,"train")


def recorded(eps,k,mode="poor",seed=7701,length=T):
    """Replay a recorded batch at a fixed time. Padding is invalid, never graded."""
    tape={i+1:e for i,e in enumerate(eps)}
    recs=[]
    for i,e in enumerate(eps):
        rng=np.random.default_rng([seed,e.shard,e.slot])
        fix=D.fixation_prior(rng,(CAP,))
        recs.append([(i,i+1,t,*fix[t]) if 0<=t<CAP else None for t in range(k-P,k+length)])
    raw=D.gather(eps,recs,None)
    return boundary(raw,tape,0,mode)


def tensors(x,part=slice(None)):
    sx,truth=x
    return TR.tensors(D.select(sx,part),DEV),torch.as_tensor(truth[part],device=DEV)


def felt(sensor):
    # Unit choice at the first layer. m and rad are small relative to the requested RGB code.
    return torch.cat((sensor[...,:3]*10.,sensor[...,3:]),-1)

