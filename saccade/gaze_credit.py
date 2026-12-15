"""Detached predictive credit on sparse factual-world snapshots."""

import numpy as np
import torch
from torch.nn import functional as F

from saccade import chooser as C, model as M

CREDIT_TARGETS = ("joint_outcome", "future_visual")


def subset_cache(cache, row, repeat):
    return dict(t=cache["t"],kv=[tuple(repeat(z[row]) for z in pair) for pair in cache["kv"]])


def take_reads(memory, reads, row, times, repeat, fix):
    """Re-place identical per-cell values at each hypothetical crop."""
    if reads is None:
        return None
    values = {s:repeat(torch.cat((r[row,times,None,:M.N],r[row,times,None,M.N+M.G:]),2).flatten(-2))
              for s,r in reads.items()}
    return M.PlaceReads(memory,{s:memory.tokens(v,fix) for s,v in values.items()})


@torch.no_grad()
def scores(model,cfg,obs,data,ri,rs,rows,t,windows,probe,seed,inputs,memory,cache,carry,
           place_now=None,place_next=None,future=None):
    den=model.denoiser
    device=rows.device
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    n=windows.shape[1]
    spread=lambda z:z.repeat_interleave(n,0)
    r,tt=spread(rows),spread(t)
    cp=C.CENTRES.to(device)
    focus=cp[windows.flatten()]
    pct=torch.full((len(r),1),M.shortcut_code(tc,k.bit_length()-1,k),device=device)
    # The branch only encodes the chosen crop, using the canonical fine encoder.
    px=M.crop(data["frames"][r,tt],focus)
    g=model.perception.sharp(px)
    cur=M.Percept(obs.p[r,tt],g,obs.v[r,tt],focus)
    tok=model.belief.percept_embed(cur,rs[r,tt])
    tok=model.belief.tokens(tok[:,None],*(data[q][r,tt,None] for q in ("reward","terminated","action")))
    y,_=model.belief(tok,M.carry_rows(carry,r))
    forecast = model.outcome.features(y[:, 1], None)
    reward = data["reward"][r, tt + 1]
    alive = ~data["terminated"][r, tt + 1]
    reward_logp = model.outcome.reward_logp(forecast, reward)
    continue_logit = model.outcome.cont_logit(forecast, reward).float()
    outcome = reward_logp + F.logsigmoid(torch.where(alive, continue_logit, -continue_logit))
    ctx=subset_cache(cache,rows,spread)
    now=place_now(focus[:,None]) if place_now is not None else None
    where=lambda u:data["position"][r,u,None] if "position" in data else None   # spatial RoPE: the frame's position
    _,kv=den.step((spread(inputs[0]),spread(inputs[1])+(tc/k)*g[:,None],spread(inputs[2])),
                  pct,data["prev_action"][r,tt,None],tuple(spread(z) for z in memory),
                  focus[:,None],ctx,place=now,pos=where(tt))
    ctx=den.commit(ctx,kv)
    gen=torch.Generator(device=device).manual_seed(seed)
    def noise(x,signal):
        return spread(x*signal+torch.randn(x.shape,device=device,generator=gen)*(1-signal))
    nxt=lambda z:z[rows,t+1,None]
    x=(noise(nxt(obs.p),tc/k),noise(nxt(obs.g),0.0),noise(nxt(obs.v),tc/k)) if future is None \
        else tuple(spread(z) for z in future)
    target=cp[probe]
    targetfix=spread(target)[:,None]
    following=place_next(targetfix) if place_next is not None else None
    _,step,_=M.shortcut_ladder(cfg)
    qcode=torch.full_like(pct,M.shortcut_code(0,step,k))
    pred=den.step(x,(pct,qcode),data["prev_action"][r,tt+1,None],
                  (model.belief.memory(y[:,1:2]),ri[r,tt+1,None]),targetfix,ctx,place=following,pos=where(tt+1))[0][1]
    v=obs.v[r,tt+1]
    cells=M.window(targetfix[:,0])
    truth=spread(M.cell_pixels(M.crop(data["frames"][rows,t+1],target)))
    visual=-M.pixel_nll(*model.pixels(model.tsp.reconstruct(pred[:,0],v,cells),v,cells),truth).mean((-1,-2))
    return torch.stack((outcome,visual),-1).reshape(len(rows),n,2)


def prefix_cache(den,history,code,pa,mem,fix,reads,pos=None):
    token,space=den.embed(history,mem,fix)
    cond=den.conds(code,pa)
    valid=torch.ones_like(code,dtype=torch.bool)
    win=den._window(code.shape[1],valid.long(),valid,code.device)
    angle=den.time_angles(torch.arange(code.shape[1],device=code.device),pos,fix)
    kv=[]
    for i,blk in enumerate(den.blocks):
        place=None if reads is None else (lambda x:reads(i,x))
        if blk.temporal:
            token,new=blk(token,cond,angle,win,None,den.phys,place=place)
            kv.append(tuple(z[:,-den.window:] for z in new))
        else:
            token=blk(token,cond,space,None,None,den.phys,place=place)[0]
    return dict(t=code.shape[1],kv=kv)


class Credit:
    def __init__(self,chunk,sites,seed,device,alternatives=4):
        self.chunk=chunk
        self.seed=seed
        self.device=device
        self.alternatives=alternatives
        self.by_step={int(t):sites[sites[:,1]==t,0] for t in np.unique(sites[:,1])}
        self.snap={}
        self.labels=[]

    def before(self,t,carry,pred):
        if t not in self.by_step:
            return None
        rows=torch.as_tensor(self.by_step[t],device=self.device)
        return M.carry_rows(carry,rows),pred[rows],rows

    def after(self,t,prior,feat,inputs,rs):
        if prior is None:
            return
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
        # Score after world backward. Share the history and noise across candidate windows.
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
        data={k:torch.as_tensor(self.chunk[k][rows[:,None],slots],device=self.device)
              for k in ("frames","prev_action","reward","terminated","action","position") if k in self.chunk}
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
        loc=torch.as_tensor(np.stack([rng.permutation(49)[:self.alternatives] for _ in range(n)]),device=self.device)
        probe=torch.as_tensor(rng.integers(49,size=n),device=self.device)
        idx=torch.arange(n,device=self.device)
        t=torch.full((n,),8,device=self.device)
        den=model.denoiser
        tc=cfg["edm"]["shortcut"]["context_signal"]
        code=torch.full((n,8),M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max),device=self.device)
        gen=torch.Generator(device=self.device).manual_seed(self.seed+437)
        tau=tc/den.k_max
        past=tuple(tau*q[:,:8]+(1-tau)*torch.randn(q[:,:8].shape,device=self.device,generator=gen) for q in x0)
        with torch.autocast(self.device.type,torch.bfloat16,enabled=cfg["p1"]["precision"]=="bf16_autocast"):
            memory=den.place
            pr=M.PlaceReads(memory,{s:z[:,:8] for s,z in reads.items()}) if reads is not None else None
            cache=prefix_cache(den,past,code,pa[:,:8],tuple(z[:,:8] for z in mem),fix[:,:8],pr,
                               data["position"][:,:8] if "position" in data else None)
            src_mem=model.belief.memory(pred[:,None]),mem[1][:,8:9]
            args=model,cfg,obs,data,mem[1],rst,idx,t
            results=[]
            for windows in loc.split(4,dim=1):
                repeat=lambda x:x.repeat_interleave(windows.shape[1],0)
                now=(lambda w:take_reads(memory,reads,idx,t,repeat,w)) if reads is not None else None
                nxt=(lambda w:take_reads(memory,reads,idx,t+1,repeat,w)) if reads is not None else None
                if check and now is not None:
                    replay=now(repeat(fix[:,8:9]))
                    for s,read in replay.reads.items():
                        torch.testing.assert_close(read,repeat(reads[s][:,8:9]),rtol=0,atol=0)
                extras=probe,self.seed+438,src,src_mem,cache,carry,now,nxt
                result=scores(*args,windows,*extras)
                if check:
                    swap=scores(*args,windows.flip(1),*extras).flip(1)
                    torch.testing.assert_close(result,swap,rtol=.01,atol=.002)
                results.append(result)
            y=torch.cat(results,dim=1)
        self.labels.clear()
        self.snap.clear()
        assert torch.isfinite(y).all()
        return q.gather(1,loc[...,None].expand(-1,-1,q.shape[-1])).detach(),y.detach()


