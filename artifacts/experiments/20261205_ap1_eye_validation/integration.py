"""Memory-enabled AP1 update smoke with a live persistent gaze learner."""
import argparse
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
L=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.branch")
V=importlib.import_module("artifacts.experiments.20261205_ap1_eye_validation.rollin")
U=importlib.import_module("artifacts.experiments.20261204_eye_depth.timing")
Q=importlib.import_module("artifacts.experiments.20261203_place_canonical.parity")
T,B,DEV=U.T,U.D.B,U.DEV
M,TR,D,C=U.M,U.TR,T.D,U.C
OUT=Path(__file__).resolve().parent/"run"


def load():
    base=torch.load(OUT.parents[1]/"20261116_p15/run/ckpt_10.pt",map_location="cpu",weights_only=False)
    trained=torch.load(Q.WEIGHTS,map_location="cpu",weights_only=False)["model"]
    model,cfg=Q.canonical(base,trained)
    # The historical auxiliary forecast predicts a different controller.
    model.gaze_forecast=None
    cfg["heads"].pop("gaze_forecast",None)
    old=model.harmoniser
    kept=[i for i,name in enumerate(old.groups) if name!="G5"]
    groups=[old.groups[i] for i in kept]
    cfg["losses"]["groups"]=groups
    model.harmoniser=M.Harmoniser(groups,1.0,old.rate).to(DEV)
    with torch.no_grad():
        model.harmoniser.log_sigma.copy_(old.log_sigma[kept])
        if old.rate is not None:
            model.harmoniser.mu.copy_(old.mu[kept])
    cfg["denoiser"]["past_glimpses"]=True
    for block in model.denoiser.blocks:
        block.past=block.temporal
    model.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    return model,cfg


def choose_sites(chunk,prefix,seed):
    rng=np.random.default_rng(seed)
    ts,ep=chunk["ts"],chunk["episode"]
    good=chunk["valid"][:,:-1]&chunk["valid"][:,1:]&(ep[:,:-1]==ep[:,1:])&(ts[:,:-1]>=prefix)
    good[:,:prefix]=False
    sites=np.stack(np.nonzero(good),1)
    take=min(16,len(sites))
    if not take:
        return np.empty((0,2),dtype=int)
    # A generic low-frequency reward-bin proxy only for the smoke. Half the
    # proposals are unstratified. The world always consumes all real frames.
    n=take//2
    keep=rng.permutation(len(sites))
    first=keep[:n]
    rew=chunk["reward"][sites[:,0],sites[:,1]+1]
    _,inv,count=np.unique(rew,return_inverse=True,return_counts=True)
    other=keep[n:]
    weights=1/count[inv[other]]
    second=rng.choice(other,take-n,replace=False,p=weights/weights.sum())
    return sites[np.r_[first,second]]


def prefix_cache(den,history,code,pa,mem,fix,reads):
    token,space=den.embed(history,mem,fix)
    cond=den.conds(code,pa)
    valid=torch.ones_like(code,dtype=torch.bool)
    win,angle=den._window(code.shape[1],valid.long(),valid,code.device)
    kv=[]
    for i,blk in enumerate(den.blocks):
        place=None if reads is None else (lambda x:reads(i,x))
        if blk.temporal:
            token,new=blk(token,cond,angle.expand(len(code),-1,-1),win,None,den.phys,place=place)
            kv.append(tuple(z[:,-den.window:] for z in new))
        else:
            token=blk(token,cond,space,None,None,den.phys,place=place)[0]
    return dict(t=code.shape[1],kv=kv)


class Credit:
    def __init__(self,chunk,prefix,seed,pay=True):
        self.chunk=chunk
        self.seed=seed
        sites=choose_sites(chunk,prefix,seed) if pay else np.empty((0,2),dtype=int)
        self.by_step={int(t):sites[sites[:,1]==t,0] for t in np.unique(sites[:,1])}
        self.snap={}
        self.labels=[]

    def before(self,t,carry,pred):
        if t not in self.by_step:
            return None
        rows=torch.as_tensor(self.by_step[t],device=DEV)
        return M.carry_rows(carry,rows),pred[rows],rows

    def after(self,t,prior,feat,inputs,rs):
        carry,pred,rows=prior
        for i,row in enumerate(self.by_step[t]):
            take=slice(i,i+1)
            self.snap[int(row),t]=(M.carry_rows(carry,take),pred[take],feat[rows[i:i+1]].detach(),
                                  tuple(x[rows[i:i+1]] for x in inputs),rs[rows[i:i+1]])

    @torch.no_grad()
    def stage(self,rows,x0,pa,memory,fix,run):
        index={int(row):i for i,row in enumerate(rows)}
        if not self.snap:
            return
        for (row,t),value in self.snap.items():
            if row not in index:
                continue
            i=index[row]
            hist=slice(t-8,t+2)
            rr=slice(i,i+1)
            take=lambda z:z[rr,hist].detach().clone()
            reads=None if run is None else {s:take(q) for s,q in run.reads.items()}
            self.labels.append((row,t,value,tuple(take(z) for z in x0),
                                tuple(take(z) for z in memory),take(fix),take(pa),reads))

    @torch.no_grad()
    def score(self,model,cfg,check=False):
        if not self.labels:
            return None
        # On a 6 GB card, score the labelled sites together after world backward.
        assert len(self.snap)==len(self.labels)
        order=sorted(self.labels,key=lambda z:(z[1],z[0]))
        cat=lambda q:torch.cat(tuple(q),0)
        rows=np.asarray([z[0] for z in order])
        times=np.asarray([z[1] for z in order])
        snap=[z[2] for z in order]
        x0=tuple(cat(z[3][i] for z in order) for i in range(3))
        mem=tuple(cat(z[4][i] for z in order) for i in range(2))
        fix=cat(z[5] for z in order)
        pa=cat(z[6] for z in order)
        reads=None if order[0][-1] is None else {s:cat(z[-1][s] for z in order) for s in order[0][-1]}
        slots=times[:,None]+np.arange(-8,2)[None,:]
        data={k:torch.as_tensor(self.chunk[k][rows[:,None],slots],device=DEV)
              for k in ("frames","prev_action","reward","terminated","action")}
        assert self.chunk["valid"][rows[:,None],slots].all()
        assert (self.chunk["episode"][rows,times,None]==self.chunk["episode"][rows[:,None],slots]).all()
        obs=M.Percept(*x0,fix)
        carry=tuple(type(c)(*(cat(getattr(z[0][i],name) for z in snap)
                              for name in c.__dataclass_fields__)) for i,c in enumerate(snap[0][0]))
        q=cat(z[2] for z in snap)
        pred=cat(z[1] for z in snap)
        src=tuple(cat(z[3][i] for z in snap) for i in range(3))
        rst=cat(z[-1] for z in snap).expand(-1,10,-1,-1)
        rng=np.random.default_rng(self.seed+436)
        n=len(rows)
        loc=torch.as_tensor(np.stack([rng.permutation(49)[:4] for _ in range(n)]),device=DEV)
        probe=torch.as_tensor(rng.integers(49,size=n),device=DEV)
        idx=torch.arange(n,device=DEV)
        t=torch.full((n,),8,device=DEV)
        den=model.denoiser
        tc=cfg["edm"]["shortcut"]["context_signal"]
        code=torch.full((n,8),M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max),device=DEV)
        gen=torch.Generator(device=DEV).manual_seed(self.seed+437)
        tau=tc/den.k_max
        past=tuple(tau*q[:,:8]+(1-tau)*torch.randn(q[:,:8].shape,device=DEV,generator=gen) for q in x0)
        with TR.autocast(DEV,cfg):
            memory=den.place
            pr=M.PlaceReads(memory,{s:z[:,:8] for s,z in reads.items()}) if reads is not None else None
            cache=prefix_cache(den,past,code,pa[:,:8],tuple(z[:,:8] for z in mem),fix[:,:8],pr)
            repeat=lambda x:x.repeat_interleave(4,0)
            now=(lambda w:L.take_reads(memory,reads,idx,t,repeat,w)) if reads is not None else None
            nxt=(lambda w:L.take_reads(memory,reads,idx,t+1,repeat,w)) if reads is not None else None
            if check and now:
                actual_fix=repeat(fix[:,8:9])
                replay=now(actual_fix)
                for s,read in replay.reads.items():
                    torch.testing.assert_close(read,repeat(reads[s][:,8:9]),rtol=0,atol=0)
            src_mem=model.belief.memory(pred[:,None]),mem[1][:,8:9]
            args=model,cfg,obs,data,mem[1],rst,idx,t
            extras=probe,self.seed+438,src,src_mem,cache,carry,now,nxt
            y=L.scores(*args,loc,*extras)
            if check:
                swap=L.scores(*args,loc.flip(1),*extras).flip(1)
                torch.testing.assert_close(y,swap,rtol=.01,atol=.002)
        self.labels.clear()
        self.snap.clear()
        assert torch.isfinite(y).all()
        return q.gather(1,loc[...,None].expand(-1,-1,q.shape[-1])).detach(),y.detach()


@contextmanager
def capture_rows(audit,rows):
    fn=M.shortcut_loss
    def loss(den,x0,pa,memory,fix,episode,valid,*args,**kw):
        out=fn(den,x0,pa,memory,fix,episode,valid,*args,**kw)
        audit.stage(rows,x0,pa,memory,fix,kw.get("place"))
        return out
    M.shortcut_loss=loss
    try:
        yield
    finally:
        M.shortcut_loss=fn


def run(steps,mode,updates):
    torch.set_num_threads(2)
    model,cfg=load()
    model.train()
    pre=8
    n=cfg["data"]["streams"]
    micro=cfg["data"]["accumulate_at_64" if steps==64 else "accumulate_at_256"]
    episodes=D.load_split(cfg)["train"]
    stream=D.Streams(episodes,n,pre,T.SEED,sensor=cfg["memory"]["sensor"])
    carry=model.belief.initial(n,DEV)
    belief=torch.zeros(n,pre+1,cfg["belief"]["width"],device=DEV)
    record=model.record.zero(n,DEV)
    place=model.denoiser.place.empty(n,pre,DEV)
    opt=torch.optim.AdamW(model.param_groups(),lr=1e-5)
    reference=T.scorer()
    head=V.Head(2*model.denoiser.W)
    head.net.load_state_dict(reference[0].state_dict())
    head.mean,head.std=reference[1:3]
    head.scale=torch.load(B.OUT/"head_120501.pt",map_location=DEV,weights_only=True)["scale"]
    learned=mode=="learned"
    eye=U.Selector("d8_native",prefill=True,head=(head.net,head.mean,head.std,.125),mixture=True) if learned else None
    if eye is not None and steps==256:
        eye.record_tile=32
    where=OUT/f"smoke_{mode}_{steps}.jsonl"
    where.write_text("")
    for up in range(1,updates+1):
        torch.cuda.synchronize()
        tick=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        chunk=stream.next(steps)
        sig=T.tape_signature(chunk,pre)
        generator=torch.Generator(device=DEV).manual_seed(T.SEED+up)
        rng=torch.rand(n,steps,device=DEV,dtype=torch.float64,generator=generator)
        credit=Credit(chunk,pre,120670+up,learned and (steps==256 or up%4==0 or up==1))
        alpha=0 if not learned else min(.8,.2*(up-1))
        if learned:
            eye.mixture.fill_(alpha)
            eye.audit=credit
            data=TR.tensors(chunk,DEV)
            with torch.no_grad(),TR.autocast(DEV,cfg):
                obs=U.E.periphery(model.perception,data["frames"])
            look,prob=eye(model,cfg,chunk,data,obs,carry,belief,record,rng,None,T.BASE_UPDATE+up,False)
            if alpha==0:
                torch.testing.assert_close(prob,torch.full_like(prob,1/49),rtol=0,atol=0)
            del data,obs
        else:
            look=(rng*49).long()
        fix=C.CENTRES[look.cpu()].numpy()
        chunk["fixation"][:,pre:]=fix
        for i,hist in enumerate(stream.hist):
            stream.hist[i]=[(*r[:3],*map(int,fix[i,-len(hist)+j])) for j,r in enumerate(hist)]
        torch.cuda.synchronize()
        pick=time.perf_counter()-tick
        boot=TR.bootstrap_rows(cfg,T.SEED,T.BASE_UPDATE+up)
        measured=[]
        for rows in np.array_split(np.arange(n),micro):
            with capture_rows(credit,rows):
                terms,cnew,bnew,rnew,place_new=TR.p1_losses(
                    model,D.select(chunk,rows),M.carry_rows(carry,rows),belief[rows],None,cfg,boot[rows],
                    T.BASE_UPDATE+up,None,record[rows],None,{k:q[rows] for k,q in place.items()})
            obj=model.harmoniser(TR.groups(terms))+terms["noise"]
            (obj/micro).backward()
            M.carry_put(carry,rows,cnew)
            belief[rows],record[rows]=bnew,rnew
            M.place_put(place,rows,place_new)
            measured.append(float(terms["g1"].detach()))
        del terms,obj,cnew,bnew,rnew,place_new
        torch.cuda.synchronize()
        start=time.perf_counter()
        labels=credit.score(model,cfg,check=up==1)
        nsites=0
        aux=None
        if labels is not None:
            nsites=len(labels[0])
            aux=head.train([labels],4)
        torch.cuda.synchronize()
        tutor=time.perf_counter()-start
        norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["optimizer"]["grad_clip"],
                                                  error_if_nonfinite=True))
        opt.step()
        torch.cuda.synchronize()
        rec=dict(update=up,mode=mode,steps=steps,tape=sig,alpha=alpha,pick_s=pick,credit_s=tutor,
                 seconds=time.perf_counter()-tick,sites=nsites,g1=float(np.mean(measured)),grad_norm=norm,
                 head_loss=aux,peak=float(torch.cuda.max_memory_allocated()/2**30),
                 resets=int(chunk["first"][:,pre:].sum()))
        with where.open("a") as f:
            f.write(json.dumps(rec)+"\n")
        print(json.dumps(rec),flush=True)
        if learned and up==1:
            head_state=dict(weights=head.net.state_dict(),optimizer=head.opt.state_dict(),rng=head.gen.get_state(),
                            mean=head.mean,std=head.std,scale=head.scale)
            path=OUT/f"head_resume_{steps}.pt"
            torch.save(head_state,path)
            saved=torch.load(path,map_location=DEV,weights_only=True)
            cloned=V.Head(2*model.denoiser.W)
            cloned.net.load_state_dict(saved["weights"])
            cloned.opt.load_state_dict(saved["optimizer"])
            cloned.gen.set_state(saved["rng"].cpu())
            cloned.mean,cloned.std,cloned.scale=(saved[k] for k in ("mean","std","scale"))
            assert labels is not None
            a=head.train([labels],1)
            b=cloned.train([labels],1)
            assert a==b
            for u,v in zip(head.net.parameters(),cloned.net.parameters()):
                torch.testing.assert_close(u,v,rtol=0,atol=0)
            del cloned,saved,labels


def isolation():
    torch.set_num_threads(2)
    model,cfg=load()
    model.eval()
    eps,_,windows=B.panel(cfg,"train")
    n=6
    pre=8
    width=48
    eps=eps[:n]
    tape=D.gather(eps,[[(i,i+1,t,*windows[i,t]) for t in range(width)] for i in range(n)],sensor=cfg["memory"]["sensor"])
    data=TR.tensors(tape,DEV)
    ix=torch.arange(n,device=DEV)
    times=(14,23,32)
    result={}
    with torch.no_grad(),TR.autocast(DEV,cfg):
        den=model.denoiser
        obs,rin,_,_,past,_=B.observations(model,data)
        for t in times:
            altered=obs.fix.clone()
            altered[:,t]=C.CENTRES.to(DEV)[(torch.arange(n,device=DEV)*9+4)%49]
            g=obs.g.clone()
            g[:,t]=U.E.fovea(model.perception,M.crop(data["frames"][:,t],altered[:,t]))
            variants=[(obs.parts(),obs.fix),((obs.p,g,obs.v),altered)]
            records=[]
            for values,fix in variants:
                carry=den.place.empty(n,pre,DEV)
                run=den.place.run(carry,data["position"],data["ts"],fix,data["episode"],data["valid"],pre)
                gen=torch.Generator(device=DEV).manual_seed(120683)
                got=M.place_context(den,values,data["prev_action"],(past,rin),fix,data["episode"],
                                    data["valid"],run,cfg,gen)
                records.append(got.reads)
            current=L.take_reads(den.place,records[0],ix,torch.full_like(ix,t),lambda x:x,
                                 altered[:,t:t+1]).reads
            ds=[]
            for i in records[0]:
                torch.testing.assert_close(current[i],records[1][i][:,t:t+1],rtol=0,atol=0)
                torch.testing.assert_close(records[0][i][:,t+1],records[1][i][:,t+1],rtol=0,atol=0)
                ds.append(float((records[0][i][:,t+5:]-records[1][i][:,t+5:]).abs().max()))
            result[str(t)]=dict(equal_current_and_following=True,sites=n,late_max=ds)
    (OUT/"place_isolation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


@torch.no_grad()
def tilecheck():
    torch.set_num_threads(2)
    model,cfg=load()
    model.eval()
    n,pre=cfg["data"]["streams"],8
    stream=D.Streams(D.load_split(cfg)["train"],n,pre,T.SEED,sensor=cfg["memory"]["sensor"])
    state=model.belief.initial(n,DEV)
    b=torch.zeros(n,pre+1,cfg["belief"]["width"],device=DEV)
    r=model.record.zero(n,DEV)
    sel=U.Selector("d8_native",prefill=True)
    records=[]
    for i in range(3):
        chunk=stream.next(64)
        a=TR.tensors(chunk,DEV)
        with TR.autocast(DEV,cfg):
            obs=U.E.periphery(model.perception,a["frames"])
        u=torch.rand((n,64),device=DEV,dtype=torch.float64,
                     generator=torch.Generator(device=DEV).manual_seed(T.SEED+i))
        args=model,cfg,chunk,a,obs,state,b,r,u,None,T.BASE_UPDATE+i,False
        sel.record_tile=None
        w,p=sel(*args)
        sel.record_tile=32
        tw,tp=sel(*args)
        d=(p-tp).abs()
        rec=dict(sites=w.numel(),changes=int((w!=tw).sum()),max_prob=float(d.max()),
                 mean_tv=float(d.sum(-1).mean()/2))
        assert rec["changes"]==0 and rec["max_prob"]==0
        records.append(rec)
    (OUT/"tilecheck.json").write_text(json.dumps(records,indent=2)+"\n")
    print(records,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("isolation","tilecheck","uniform","learned"))
    p.add_argument("--steps",type=int,choices=(64,256),default=64)
    p.add_argument("--updates",type=int,default=9)
    a=p.parse_args(ARGS)
    if a.mode=="isolation":
        isolation()
    elif a.mode=="tilecheck":
        tilecheck()
    else:
        run(a.steps,a.mode,a.updates)
