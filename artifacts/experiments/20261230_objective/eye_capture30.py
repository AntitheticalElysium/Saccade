"""Observe the original counterfactual crop computation without changing any choice, action or weight."""
from objective_base import *
import paired30 as PX
import looktest17 as G
from dataclasses import fields

SITES=15
OUT=OR/"eye"
TRUE_AGES=(1,4,16,64,256)
FIELDS=("likelihood","repeat","m","degree","location","turn","fixed_uncertainty","uncertainty","xysquared","reduced")
HORIZONS=("now","next")
WINDOWS=49
RANK=("1","4","16","64","256","first")
HOLDOUTS=96
TRAIN=192


def universal(t,seed):
    # One immutable set of reference dates per site, identical across all candidate looks.
    a=S.samples(t,14,rng(seed+41))
    c=S.samples(t,14,rng(seed+42))
    b=torch.cat((t[:,None].minimum(torch.as_tensor(TRUE_AGES,device=t.device)),t[:,None]),1)
    return torch.cat((a,c,b),-1)


def measures(out,target):
    pos,ang,_=S.nll(out,target,True)
    m=(out[...,:2]-target[...,:2]).norm(dim=-1)
    theta=torch.atan2(out[...,3],out[...,2])-target[...,2]
    error=(theta.sin().atan2(theta.cos())).abs()*(180./math.pi)
    # Crude diagnostic decomposition. Hold the dispersion predictions across windows
    # at their within-site mean in parameter space. No change to the student or its reward.
    shared=out.double().mean(1,keepdim=True).float()
    spread=shared[...,4:].expand_as(out[...,4:])
    fixed=S.nll(torch.cat([out[...,:4],spread],-1),target)
    k=out[...,7].expm1()
    i0=torch.special.i0e(k)
    entropy=(out[...,4:6].sum(-1)+.5*torch.log1p(-out[...,6].square())
             +i0.log()+k*(1.-torch.special.i1e(k)/i0))  # up to constants
    return torch.stack([(pos+ang)/3,m,error,pos,ang,fixed,entropy,m.square()],-1)


def answers(net,a,t,r,tm,after,truth,seed):
    # after [sites,49,2,256]. Third axis: state after the glimpse and state after command.
    # Train and evaluate at the recording's relative movement, never at the impaired reading.
    when=t["ts"][r,tm]
    lag=universal(when,seed)
    old=when[:,None]-lag
    offset=tm[:,None]-P-lag
    j=torch.where(offset>=0,CAP+offset,old)
    assert (j>=0).all() and (old<when[:,None]).all()
    ref=a.refs[r[:,None],j]
    src=truth[r[:,None],old]
    cur=truth[r[:,None],when[:,None]+ids(2,when)]
    paths=lag[:,None,None]+ids(2,when)[None,None,:,None]
    with same(after):
        target=S.relative(cur[:,None,:,None,:],src[:,None,None])
        post=net.space(after.float(),ref.float()[:,None,None],paths)
        all_terms=measures(post,target)
    with TR.autocast(DEV,net.cfg):
        reduced=net.space(after,ref[:,None,None],paths)
    with same(after):
        low=S.nll(reduced,target)
        main=all_terms[...,:14,:].mean(-2)
        second=all_terms[...,14:28,0].mean(-1)
        by_age=all_terms[...,28:,:]
        cols=torch.cat((main[...,:1],second[...,None],main[...,1:],low[...,:14].mean(-1,keepdim=True)),-1)
        assert cols.shape[-1]==len(FIELDS) and torch.isfinite(cols).all() and torch.isfinite(by_age).all()
        return cols,by_age


class Snapshot:
    def __init__(self,net,eye,eps,unit):
        self.net,self.eye=net,eye
        self.truth=torch.as_tensor(np.stack([senses.tapes(ep,1,0,"poor")[1] for ep in eps]),device=DEV)
        self.group=[]
        self.unit=unit
        self.max_check=0.

    def __call__(self,eps,k,t,live,a,seed):
        if k==0:return
        pieces=[]
        for j in range(0,len(eps),2):
            sites=np.array([[r,P+G.fixed(eps[r],k)] for r in range(j,min(j+2,len(eps)))])
            pseed=seed+813+j
            outputs=[]
            windows=[]
            original=Eye.score
            def record(*args):
                captured=[]
                handle=self.net.belief.register_forward_hook(lambda mod,inp,res:captured.append(res[0].detach()))
                try:
                    pair=original(*args)
                finally:
                    handle.remove()
                assert len(captured)==1
                n=len(sites)
                outputs.append(captured[0].view(n,-1,2,256))
                windows.append(args[5].detach())
                return pair
            with patch.object(Eye,"score",record),TR.autocast(DEV,self.net.cfg):
                x,key,raw,age,y=Eye.packet(self.net,a,t,live.book,sites,pseed,WINDOWS,check=self.unit)
            r,tm=torch.as_tensor(sites.T,dtype=torch.long,device=DEV)
            with same(x):
                pred=torch.stack([self.eye(x,key,raw,age.long(),mode) for mode in G.OPTIONS],1)
            if self.unit:
                normal=torch.cat(outputs[::2],1)
                reversed_order=torch.cat([z.flip(1) for z in outputs[1::2]],1)
                torch.testing.assert_close(normal,reversed_order,atol=.005,rtol=.01)
                windows=windows[::2]
                self.max_check=max(self.max_check,float((normal-reversed_order).abs().max()))
            else:
                normal=torch.cat(outputs,1)
            at=torch.cat(windows,1)
            assert (at.sort(-1).values==ids(49,r)[None]).all()
            z,by_age=answers(self.net,a,t,r,tm,normal,self.truth,pseed)
            # Same actual site labels for every model. The policy never sees y, z or reference poses.
            record=dict(x=x,key=key,raw=raw,age=age,y=y,pred=pred,win=at.short(),z=z,lag=by_age,site=t["ts"][r,tm],
                        reward=t["reward"][r,tm+1],aim=t["fixation"][r,tm])
            pieces.append({key:v.detach().cpu() for key,v in record.items()})
        self.group.append({key:torch.cat([p[key] for p in pieces]) for key in pieces[0]})

    def result(self):
        return {k:torch.stack([q[k] for q in self.group],1).contiguous() for k in self.group[0]}


def names(part):
    split=D.load_split(cfg17())
    if part=="train":
        examples=split["train"]
        sample=np.random.default_rng(73082).permutation(len(examples))[:TRAIN]
        return [examples[i] for i in sample]
    if part=="unit":
        return split["train"][60:64]
    assert part=="dev"
    return SEL.selected(split)


def dump_eye(p,d):
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix(".part")
    torch.save(d,temp)
    temp.replace(p)


@torch.no_grad()
def collect(arm,part,count=None):
    import shutil
    eps=names(part)
    net,eye,stamp=PX.load(arm)
    net.eval().requires_grad_(False)
    eye.eval().requires_grad_(False)
    if count is not None:eps=eps[:count]
    start=time.monotonic()
    for ix in range(0,len(eps),4):
        output=OUT/arm/part/f"group{ix:03d}.pt"
        if output.exists() and part!="unit":
            cache=torch.load(output,weights_only=False,mmap=True)
            assert cache["sha"]==stamp and cache["source"]==digest(Path(__file__)) and cache["maze"]==[e.key for e in eps[ix:ix+4]]
            continue
        group=eps[ix:ix+4]
        assert len(group)==4 and (part=="dev")==(group[0].shard in range(2,6))
        watcher=Snapshot(net,eye,group,part=="unit")
        R.play(net,group,"poor",watcher,skip_answers=True)
        d=watcher.result()
        assert d["z"].shape==(4,SITES,49,2,len(FIELDS))
        comparisons={}
        if arm=="original" and part=="dev":
            with np.load(J/f"run/looks/g{ix:02d}.npz") as z:
                assert z["checkpoint"]==stamp and np.array_equal(z["site"],d["site"].numpy())
                assert np.array_equal(z["maze"],np.array([[e.shard,e.slot] for e in group]))
                for tag in ("pred","y"):
                    delta=float(np.max(np.abs(z[tag]-d[tag].numpy())))
                    comparisons[tag]=delta
                    assert delta==0.,(tag,delta)
        print(part,ix+4,"checks",watcher.max_check,comparisons,"sec",round(time.monotonic()-start,2),
              "GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
        if part=="unit":
            report("eye_unit_"+arm,dict(finite=True,checkpoint=stamp,max_reordered_state=watcher.max_check,
                                     peak=torch.cuda.max_memory_allocated()/2**30))
            continue
        if shutil.disk_usage(O).free<6*2**30: raise RuntimeError("less than 6 GiB disk")
        dump_eye(output,dict(**d,scale=eye.scale.cpu(),temperature=net.cfg["fixation"]["predictive_eye"]["temperature"],
                             maze=[e.key for e in group],sha=stamp,source=digest(Path(__file__))))


if __name__=="__main__":
    assert GPU
    with runtime():
        collect(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else None)
