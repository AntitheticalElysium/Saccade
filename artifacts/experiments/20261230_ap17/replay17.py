"""Frozen-world replays, with no forward access to any judge except the explicitly blinded diagnostic inputs.
Run as a script with startup first. Each block is lived once, then read out at arbitrarily many dates.
"""
from startup import *
import eye17 as Eye
import world17 as W
import experience as E
import relation17 as S
import senses
import selection17 as SEL
from contextlib import ExitStack
import time
import os
DEST=RUN/"replay"
CASES=("poor","good","clean","off","moments","shuffle","round1","round2","round3","deaf","active","control")


def load(update=2500):
    p=RUN/"pilot"/f"step{update:04d}.pt"
    chk=torch.load(p,weights_only=False,map_location="cpu",mmap=True)
    assert not chk["test"] and update==chk["k"] and update<=2500
    assert chk["cfg"]==cfg17()
    for f,h in {**chk["prov"]["source_sha256"]}.items():
        if update==250 and (ROOT/f)==(HERE/"drawing.py"):
            import recovery17
            recovery17.only_patch()
            assert h==recovery17.BEFORE
        else:
            assert digest(ROOT/f)==h,f
    assert digest(ROOT/"artifacts/maze_v2/manifest.json")==chk["prov"]["manifest_sha256"]["artifacts/maze_v2"]
    net=W.model(chk["cfg"])
    net.load_state_dict(chk["model"])
    eye=Eye.Candidate(net.cfg,net.denoiser.place.fields).to(DEV)
    eye.load_state_dict(chk["eye"])
    for m in net,eye:
        m.eval().requires_grad_(False)
    return net,eye,digest(p)


def pack(path,**items):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f,**items)
    tmp.replace(path)


def ask_at(net,before,after,when,which,filed=None):
    """Answer on named earlier encounters only after the causal replay. Multiple references allowed."""
    n=len(after)
    current=torch.as_tensor(when,device=DEV).long()
    old=torch.as_tensor(which,device=DEV).long()
    lag=current[...,None]-old
    if (lag<0).any():
        raise ValueError("reference is in the future")
    source=batch_take(after,old).float()
    # Within a block the head received the current percept-state precision.
    # An older reference must be read from the actual (bf16) archive, as in training.
    if filed is not None:
        older=old//T<current[...,None]//T
        source=torch.where(older[...,None],batch_take(filed,old).float(),source)
    y=[]
    for scene in before,after:
        answer=net.space(batch_take(scene,current),source,lag)
        # Identity is a coordinate convention, never an evaluated age unless specified.
        same_ref=answer.new_tensor([0.,0.,1.,0.,-5.,-5.,0.,7.])
        answer=torch.where((lag==0)[...,None],same_ref,answer)
        y.append(answer)
    return torch.stack(y,-2).cpu().numpy()


def collect_answers(net,before,after,eps,filed=None):
    data=[]
    for i,e in enumerate(eps):
        pre,post=before[i:i+1],after[i:i+1]
        stored=None if filed is None else filed[i:i+1]
        t=SEL.DATES
        h=np.stack([np.maximum(t-lag,0) if lag!="first" else np.zeros_like(t) for lag in SEL.TAGS],-1)
        age=ask_at(net,pre,post,t[None],h[None],stored)[0]
        rays=SEL.maps(e)
        src,cell,at,dest=rays.T
        pixels=ask_at(net,pre,post,at[None],src[None,:,None],stored)[0,:,0] if len(at) else np.empty((0,2,8))
        prev=ask_at(net,pre,post,(at-1)[None],src[None,:,None],stored)[0,:,0,1] if len(at) else np.empty((0,8))
        p=SEL.slices(e)
        dates=np.stack([p["cut"]-1,p["cut"],p["q"]],1)
        old=np.repeat(p["s"][:,None,:],3,1)
        ans=ask_at(net,pre,post,dates.reshape(1,-1),old.reshape(1,-1,2),stored)[0].reshape(-1,3,2,2,8)
        # Supplemental, after the primary readouts. More ages and a reference substitution.
        dates=np.arange(3,1001,4)
        lag=np.asarray([1,2,4,8,12,16,24,32,48,64,128,256,512])
        past=(dates[:,None]-lag).clip(min=0)
        extra=ask_at(net,pre,post,dates[None],past[None],stored)[0,:,:,1]
        # Only the earlier reference changes. Each group uses the same clock, exposure and instrument.
        b=(i+1)%len(after)
        j=torch.as_tensor(past,device=DEV).long()
        ref=after[b,j].float()
        if filed is not None:
            ref=torch.where((j//T<torch.as_tensor(dates,device=DEV)[:,None]//T)[...,None],filed[b,j].float(),ref)
        wrong=net.space(after[i,torch.as_tensor(dates,device=DEV)],ref,torch.as_tensor(dates,device=DEV)[:,None]-j)
        data.append(dict(ages=age,rays=pixels,pair=ans,previous=prev,extra=extra,stamp=dates,lags=lag,
                         reference_swap=wrong.cpu().numpy(),source_swap=np.array([eps[b].shard,eps[b].slot])))
    return data


class Inspect:
    def __init__(self,core,case,eps=None):
        self.eps=eps
        self.core=core
        self.case=case
        self.denied={"off":(0,1,2),"round1":(0,),"round2":(1,),"round3":(2,)}.get(case,())
        self.hooks=[]

    def __enter__(self):
        self.core.denied=self.denied
        self.mass={}
        self.returns={}
        self.tick=0
        self.sharing={}
        self.saved=[]
        if self.case=="poor":
            def tally(k,w,born,now):
                # Every eighth percept. Candidate count and whole-moment multiplicity matter.
                s=w[:,7::8]
                used=s.sum(-1)
                neff=used.square()/s.square().sum(-1).clamp_min(1.e-9)
                cells=s[...,s.shape[-1]//82:].sum(-1)
                vals=torch.stack((used,cells,neff,s.max(-1).values),-1)
                self.mass.setdefault(k,[]).append(vals.cpu())
                if self.eps is not None:
                    # The same visual patch at a fixed older time. Condition on that moment,
                    # cancelling shared age and all moment fields. Compare just before the
                    # surface becomes visible again and just after. Do not condition on uptake.
                    start=self.tick
                    m=born.shape[1]//82
                    for i,e in enumerate(self.eps):
                        src,cell,at,_=SEL.maps(e).T
                        choose=(at>start)&(at<start+T)
                        if not choose.any():
                            continue
                        j,c,u=[torch.as_tensor(z[choose],device=DEV).long() for z in (src,cell,at-start)]
                        assert (born[i,m+j*81+c]==j).all()
                        cols=m+j[:,None]*81+torch.arange(81,device=DEV)
                        def relative(where):
                            w0=w[i,where[:,None],:,cols]
                            return 81*w0[torch.arange(len(c),device=DEV),c]/w0.sum(1).clamp_min(1.e-30)
                        self.returns.setdefault((k,i),[]).append(torch.stack([relative(u-1),relative(u)],1).cpu())
            self.core.trace=tally
            for k,q in enumerate(self.core.q):
                def weights(_,inputs,outputs,k=k):
                    _,count,scale,none=outputs
                    part=count[:,7::8,0].float()
                    share=F.normalize(part,p=1,dim=-1).unflatten(-1,(13,2)).sum(-1)
                    self.sharing.setdefault(k,[]).append(share.cpu())
                self.hooks.append(q.register_forward_hook(weights))
        if self.case=="off":
            def snapshot(_,values):
                self.saved.append(values[0][:,::2].cpu().clone())
            self.hooks.append(self.core.register_forward_pre_hook(snapshot))
        return self

    def __exit__(self,*a):
        self.core.trace=self.core.source=None
        self.core.denied=()
        for hook in self.hooks: hook.remove()


def seq(block):
    return torch.cat(block,1)[:,:CAP]


def same_noise(eps,k):
    # Seed by replay group and block, independent of which answers are being read.
    e=eps[0]
    return 212300+e.shard*2500+e.slot*19+k//T


@torch.no_grad()
def play(net,eps,case,callback=None,source=None,skip_answers=False,mode_override=None):
    mode=mode_override or (case if case in senses.MODES else "poor")
    test=case if case in ("moments","shuffle") else "normal"
    live=W.initial(net,len(eps))
    before,after,pay,logp,mean_loss=[],[],[],[],[]
    noise=W.dice(1)
    with Inspect(net.belief.recollection,case,eps if not skip_answers else None) as choice, TR.autocast(DEV,net.cfg):
        for j,k in enumerate(range(0,CAP,T)):
            choice.tick=k
            t,_=senses.tensors(senses.recorded(eps,k,mode,seed=0))
            SEL.dim(t,eps,case)
            if case=="deaf":
                choice.core.source=[a.to(DEV) for a in source[3*j:3*j+3]]
            seed=same_noise(eps,k)
            a=W.forward(net,t,live,seed,test)
            h=net.outcome.features(a.prior[:,P:],None)
            r=t["reward"][:,P:]
            pay.append(net.outcome.reward_logp(h,torch.ones_like(r)).exp().float())
            logp.append(net.outcome.reward_logp(h,r).float())
            v=M.place_context(net.denoiser,a.x0,t["prev_action"],a.memory,t["fixation"],t["episode"],t["valid"],
                              a.pos,a.draw,net.cfg,noise)
            before.append(a.prior[:,P:].detach())
            after.append(a.state.detach())
            if callback:
                callback(eps,k,t,live,a,seed)
            live.accept(a,t)
            del a,v,t
        d=seq(after)
        y=seq(before)
        items=[{} for _ in eps] if skip_answers else collect_answers(net,y,d,eps,live.book.belief(net.denoiser.place.fields))
        m=net.denoiser.place.fields
        # The frozen earlier reference is the same representation retrieval sees. All rows from the same life.
        filed=live.book.belief(m)[:,:d.shape[1]]
        gap=float((filed-d.to(filed.dtype)).abs().max())
        assert gap==0,gap
        lp,pd=seq(logp).cpu().numpy(),seq(pay).cpu().numpy()
        for i,e in enumerate(eps):
            a=items[i]
            a.update(group=np.array([e.shard,e.slot]),reward_logp=lp[i],reward_prob=pd[i],
                     check=d[i,::8,:16].float().cpu().numpy())
            if case=="poor" and not skip_answers:
                a["return_attention"]=np.stack([torch.cat(choice.returns.get((q,i),[torch.zeros(0,2,4)]),0).numpy() for q in range(3)])
                a["weights"]=torch.stack([torch.cat(choice.mass[q],1)[i,:125] for q in range(3)]).numpy()
                a["share"]=torch.stack([torch.cat(choice.sharing[q],1)[i,:125] for q in range(3)]).numpy()
        return items,choice.saved


def path(update,case,e):
    return DEST/str(update)/case/f"{e.shard}-{e.slot}.npz"


def fetch(update,case,e):
    with np.load(path(update,case,e)) as a:
        assert tuple(a["group"])==(e.shard,e.slot)
        return dict(a)


def run(update,cases,amount=None,batch=4):
    assert all(c in CASES for c in cases)
    net,eye,stamp=load(update)
    episodes=SEL.selected(D.load_split(net.cfg))[:amount]
    start=time.monotonic()
    pairs=sorted(set(cases),key=lambda key:(key!="off",key=="deaf",key))
    for a in range(0,len(episodes),batch):
        eps=episodes[a:a+batch]
        sources=None
        for case in pairs:
            before=time.monotonic()
            locations=[path(update,case,e) for e in eps]
            if all(p.exists() for p in locations) and not (case=="off" and "deaf" in cases):
                for p in locations:
                    with np.load(p) as z:
                        assert z["checkpoint"]==stamp and z["batch"]==batch
                continue
            if case=="deaf" and sources is None:
                _,sources=play(net,eps,"off",skip_answers=True)
            results,seen=play(net,eps,case,source=sources)
            if case=="off": sources=seen
            for report,out in zip(results,locations):
                assert all(np.isfinite(x).all() for x in report.values())
                pack(out,**report,checkpoint=stamp,batch=batch)
            print(update,a+len(eps),case,"seconds",round(time.monotonic()-before,2),
                  "elapsed",round(time.monotonic()-start,1),"GiB",round(torch.cuda.max_memory_allocated()/2**30,2),flush=True)
    return len(episodes)


if __name__=="__main__":
    assert GPU
    what=sys.argv[2] if len(sys.argv)>2 else "all"
    with runtime():
        run(int(sys.argv[1]),CASES if what=="all" else what.split(","),int(sys.argv[3]) if len(sys.argv)>3 else None,
            int(sys.argv[4]) if len(sys.argv)>4 else 4)

