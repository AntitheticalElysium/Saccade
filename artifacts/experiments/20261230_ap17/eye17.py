"""One AP1 eye in shadow. Its new optional read asks the same evidence as the world.
Only the eye's private parameters get the outcome / future-detail counterfactual credit.
"""
from startup import *
from dataclasses import fields
import world17 as W
from experience import recall, width, access, Offers, cat
import senses
import relation17 as S
from saccade import predictive_eye as PE


class Candidate(GR.LookHead):
    def __init__(self,cfg,f):
        recipe=cfg["fixation"]["predictive_eye"]
        super().__init__(512,recipe["hidden"])
        self.register_buffer("mean",torch.zeros(512))
        self.register_buffer("std",torch.ones(512))
        self.register_buffer("scale",torch.ones(2))
        self.search=AS.Question(512,f.sizes(),4,cfg["memory"]["asking"]["mamba"],empty=False)
        self.register_buffer("enabled",f.there(),persistent=False)
        self.view=nn.Linear(width(f),24,bias=False)
        self.memoried=nn.Linear(4*26,512,bias=False)
        # The read varies with the individual window *before* the nonlinear comparison.
        nn.init.zeros_(self.memoried.weight)

    def forward(self,windows,key,raw,age,mode="normal",tally=None):
        h=(windows.float()-self.mean)/self.std
        if mode=="off":
            return super().forward(h)
        now=torch.full((len(h),),CAP,device=h.device,dtype=torch.long)
        born=torch.where(age>=1,CAP-age,-1)
        gone=torch.zeros(h.shape[:2],device=h.device,dtype=torch.bool)
        v=self.view(raw.float())
        if mode=="shuffle":
            # This is used at evaluation only. Reverse among eligible values, never among padding.
            n=born>=0
            order=n.long().cumsum(1)
            inv=torch.argsort(torch.where(n,-order,order.new_full((),100000)),dim=1)
            ix=inv.gather(1,(order-1).clamp_min(0))
            v=batch_take(v,ix)
        y=recall(self.search,h,self.enabled,key.float(),v,born,now,gone,tally,simultaneous=True)
        return super().forward(h+self.memoried(y))


def sites(cfg,net,chunk,update):
    r=cfg["fixation"]["predictive_eye"]
    seed=1000003+17*update
    due=(update+1)*1024>r["label_after_frames"] and ((update+1)*1024-r["label_after_frames"])%r["label_interval"]==0
    return PE.select_sites(chunk,net,P,r["sites"],np.random.default_rng(seed+1)) if due else np.empty((0,2),int)


def contents(net,t,book,r,tm,seed):
    """Only committed data available before the block. Mask a new life in this block."""
    f=net.denoiser.place.fields
    bank=access(f,book,t,net.cfg["ap17"]["eye_cells"],W.dice(seed+202),whole=False).part(r)
    when=t["ts"][r,tm]
    valid=(bank.born>=0)&(t["world"][r,tm]==t["world"][r,P])[:,None]
    age=(when[:,None]-bank.born).masked_fill(~valid,-1)
    return bank.key.half(),bank.raw.half(),age


def prelook(net,p,v,ri,pred,prev,gen):
    """All 49 windows. Only the current coarse picture, prior belief, earlier record and command.
    Does not accept the new fixation, crop, posterior, reward, future command or range as arguments."""
    den=net.denoiser
    n=len(p)
    k=den.k_max
    tc=net.cfg["shortcut"]["context_signal"]
    def add(x,tau):
        return tau*x+(1-tau)*torch.randn(x.shape,device=x.device,generator=gen)
    pc,vc=add(p,tc/k),add(v,tc/k)
    g0=(1-tc/k)*torch.randn(n,1,9,64,device=p.device,generator=gen)
    code=torch.full_like(prev,M.shortcut_code(tc,k.bit_length()-1,k))
    base=GR.physical_base(den,pc,vc,ri,code,prev)
    i=ids(81,p)
    a=cat(((i%9)[:,None]*den.f_space,(i//9)[:,None]*den.f_space))
    angle=cat((a,a.new_zeros((1+den.K,a.shape[-1]))),0)[None,None,None]
    zero=p.new_zeros((n,1,1))
    rot=den.time_angles(zero.new_zeros(()),zero).unsqueeze(-3)
    token=GR.current_tokens(den,base,net.belief.memory(pred),(angle.cos(),angle.sin()),(rot.cos(),rot.sin()))
    return GR.take_windows(token,M.WINDOWS.to(p.device)),(pc,g0,vc)


@torch.no_grad()
def prior_at(net,a,t,r,tm):
    """Recover the causal carry before selected sites from the *same* history, with no input comparison."""
    b=net.belief
    embed=b.percept_embed(a.pc,a.rst)
    tok=b.tokens(embed,*(t[k][:,P:] for k in ("reward","terminated","action")),senses.felt(t["felt"][:,P:]))
    pieces=[]
    for j in range(len(r)):
        n=int(tm[j])-P
        z=r[j:j+1]
        carry=M.carry_rows(a.before,z)
        if n:
            fresh=t["first"][z,P:P+n]
            _,carry=b(tok[z,:2*n],carry,fresh.long().cumsum(1).repeat_interleave(2,1),fresh=fresh)
        pieces.append(carry)
    return tuple(type(c)(*(cat([getattr(entry[i],f.name) for entry in pieces],0) for f in fields(c))) for i,c in enumerate(pieces[0]))


class NextRead:
    """After a counterfactual crop recompute the next prior, the uncertain addresses and the next questions.
    Nothing filed during this branch is handed back to the main agent."""
    def __init__(self,net,a,r,t,y):
        draw=a.draw
        self.mem=draw.mem
        self.r=r
        self.snapshot=sh=draw.snapshot
        lag=sh["lag"][r,t+1]
        # All eligible sources here predate the branch. The same mask applies under every alternative.
        refs=sh["ref"][r]
        eligible=sh["mask"][r,t+1]
        rel=net.space(y[:,1],refs.masked_fill(~eligible[...,None],0.),lag.clamp_min(1))
        pts=sh["points"][r]
        dirs=S.directions(pts,rel[:,:,None])
        dirs=dirs*(ids(dirs.shape[2],y)>0)[None,None,:,None]
        self.meta=draw.meta[r,t+1,None].clone()
        self.meta[:,:,:-1,:4]=dirs.flatten(1,2)[:,None]
        self.key=draw.key[r]
        self.done={}

    def __call__(self,i,x):
        s=i//2
        if s not in self.done:
            self.done[s]=self.mem.retrieve(s,x[:,:,:81],self.key,self.snapshot[s][self.r],self.meta)
        return self.mem.inject(i,x,self.done[s])


def score(net,a,t,r,tm,choice,probe,src,cache,carry,future):
    den=net.denoiser
    k,tc=den.k_max,net.cfg["shortcut"]["context_signal"]
    n=choice.shape[1]
    spread=lambda z:z.repeat_interleave(n,0)
    pick=spread(ids(len(r),r))
    rr,tt=spread(r),spread(tm)
    centres=M.CENTRES.to(DEV)
    focus=centres[choice.flatten()]
    pct=torch.full((len(rr),1),M.shortcut_code(tc,k.bit_length()-1,k),device=DEV)
    g=net.perception.sharp(M.crop(t["frames"][rr,tt],focus))
    cur=M.Percept(a.x0[0][rr,tt],g,a.x0[2][rr,tt],focus)
    tok=net.belief.percept_embed(cur,a.rst[rr,tt-P])
    tok=net.belief.tokens(tok[:,None],*(t[q][rr,tt,None] for q in ("reward","terminated","action")),senses.felt(t["felt"][rr,tt,None]))
    y,_=net.belief(tok,M.carry_rows(carry,pick))
    h=net.outcome.features(y[:,1],None)
    reward=t["reward"][rr,tt+1]
    alive=~t["terminated"][rr,tt+1]
    c=net.outcome.cont_logit(h,reward).float()
    outcome=net.outcome.reward_logp(h,reward)+F.logsigmoid(torch.where(alive,c,-c))
    ctx=GC.subset_cache(cache,ids(len(r),r),spread)
    now=GC.take_reads(den.place,a.draw.reads,r,tm,spread)
    _,kv=den.step((spread(src[0]),spread(src[1])+(tc/k)*g[:,None],spread(src[2])),
                  pct,t["prev_action"][rr,tt,None],tuple(z[rr,tt,None] for z in a.memory),
                  focus[:,None],ctx,a.pos[rr,tt,None],place=now)
    ctx=den.commit(ctx,kv)
    # A forecast must never reuse geometry inferred from the factual glimpse.
    lag=(ids(4,r).flip(0)+1).expand(len(rr),4)
    prev=a.refs[rr[:,None],S.indices(t["ts"],lag[0].expand(*t["ts"].shape,4))[rr,tt+1]]
    prev[:,-1]=y[:,0].float()
    rel=net.space(y[:,1],prev,lag)
    pos=a.pos[rr,tt+1,None].clone()
    pos[...,336:-3]=rel.flatten(1)[:,None]
    nxt=NextRead(net,a,rr,tt,y)
    probe_fix=centres[spread(probe)][:,None]
    _,step,_=M.shortcut_ladder(net.cfg)
    qc=torch.full_like(pct,M.shortcut_code(0,step,k))
    pred=den.step(tuple(spread(z) for z in future),(pct,qc),t["prev_action"][rr,tt+1,None],
                  (net.belief.memory(y[:,1:2]),a.memory[1][rr,tt+1,None]),probe_fix,ctx,pos,place=nxt)[0][1]
    v=a.x0[2][rr,tt+1]
    cell=M.window(probe_fix[:,0])
    truth=M.cell_pixels(M.crop(t["frames"][rr,tt+1],probe_fix[:,0]))
    visual=-M.pixel_nll(*net.pixels(net.tsp.reconstruct(pred[:,0],v,cell),v,cell),truth).mean((-1,-2))
    return torch.stack((outcome,visual),-1).reshape(len(r),n,2)


@torch.no_grad()
def packet(net,a,t,book,where,seed,n=4,check=False):
    if not len(where):
        return None
    r,tm=torch.as_tensor(where.T,dtype=torch.long,device=DEV)
    den=net.denoiser
    rng=np.random.default_rng(seed+436)
    choices=torch.as_tensor(np.stack([rng.permutation(49)[:n] for _ in where]),device=DEV)
    probe=torch.as_tensor(rng.integers(49,size=len(r)),device=DEV)
    tc,k=net.cfg["shortcut"]["context_signal"],den.k_max
    code=torch.full((len(r),P),M.shortcut_code(tc,k.bit_length()-1,k),device=DEV)
    tr=tm[:,None]+torch.arange(-P,0,device=DEV)
    assert (t["world"][r[:,None],tr]==t["world"][r,tm,None]).all()
    gen=W.dice(seed+437)
    pp=lambda z:z[r,tm,None]
    with TR.autocast(DEV,net.cfg):
        item,src=prelook(net,pp(a.x0[0]),pp(a.x0[2]),pp(a.memory[1]),pp(a.prior),pp(t["prev_action"]),gen)
        key,raw,age=contents(net,t,book,r,tm,seed)
        carry=prior_at(net,a,t,r,tm)
        prev=lambda z:z[r[:,None],tr]
        draw=lambda z:torch.randn(z.shape,device=DEV,generator=gen)
        past=tuple(tc/k*prev(q)+(1-tc/k)*draw(prev(q)) for q in a.x0)
        reads=M.PlaceReads(den.place,{s:prev(q) for s,q in a.draw.reads.items()})
        cache=GC.prefix_cache(den,past,code,prev(t["prev_action"]),tuple(prev(q) for q in a.memory),
                              prev(t["fixation"]),prev(a.pos),reads)
        future=tuple(x*lev+(1-lev)*draw(x) for x,lev in zip((v[r,tm+1,None] for v in a.x0),(tc/k,0.,tc/k)))
        ans=[]
        for group in choices.split(4,dim=1):
            fn=lambda w:score(net,a,t,r,tm,w,probe,src,cache,carry,future)
            y=fn(group)
            if check:
                torch.testing.assert_close(y,fn(group.flip(1)).flip(1),rtol=.005,atol=.001)
            ans.append(y)
    result=cat(ans,1)
    assert torch.isfinite(result).all()
    feat=item.gather(1,choices[...,None].expand(-1,-1,item.shape[-1]))
    return feat.half(),key,raw,age.short(),result


class Lesson:
    def __init__(self,cfg,f,small=False):
        self.cfg=cfg
        self.r=dict(cfg["fixation"]["predictive_eye"])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(73092)
            self.eye=Candidate(cfg,f).to(DEV)
        self.opt=torch.optim.AdamW(self.eye.parameters(),lr=self.r["lr"],weight_decay=self.r["weight_decay"])
        self.buffer=[]
        self.labels=self.steps=self.version=0
        self.ready=False
        if small:
            self.r.update(bootstrap_sites=8,bootstrap_steps=6,bootstrap_alternatives=7)

    def state(self):
        return dict(eye=self.eye.state_dict(),opt=self.opt.state_dict(),buffer=self.buffer,
                    labels=self.labels,steps=self.steps,version=self.version,ready=self.ready)

    def load(self,state):
        self.eye.load_state_dict(state["eye"])
        self.opt.load_state_dict(state["opt"])
        self.buffer=[tuple(q.cpu() for q in batch) for batch in state["buffer"]]
        self.labels,self.steps,self.version,self.ready=(state[k] for k in ("labels","steps","version","ready"))

    def learn(self,packets,seed):
        batches=[q for q in packets if q is not None]
        if not batches:
            return None
        fresh=tuple(torch.cat(z) for z in zip(*batches))
        self.labels+=len(fresh[0])
        first=not self.ready
        if first:
            self.buffer.append(tuple(q.cpu() for q in fresh))
            if self.labels<self.r["bootstrap_sites"]:
                return dict(labels=self.labels,ready=False)
            self.buffer=[tuple(torch.cat(z) for z in zip(*self.buffer))]
            feat,labels=self.buffer[0][0].float(),self.buffer[0][-1]
            self.eye.mean.copy_(feat.mean((0,1)))
            self.eye.std.copy_(feat.std((0,1)).clamp_min(.02))
            self.eye.scale.copy_((labels-labels.mean(1,True)).square().mean((0,1)).sqrt().clamp_min(1.e-5))
            self.ready=True
        gen=torch.Generator(device="cpu").manual_seed(seed)

        def loss(batch,num):
            idx=torch.randint(len(batch[0]),(num,),generator=gen)
            x,k,v,a,y=(part[idx.to(part.device)].to(DEV) for part in batch)
            out=self.eye(x,k,v,a.long())
            return ((out-out.mean(1,True)-(y-y.mean(1,True))/self.eye.scale)**2).mean()

        for _ in range(self.r["bootstrap_steps"] if first else self.r["head_steps"]):
            n=self.r["batch"]
            error=loss(self.buffer[0],n) if first else .5*(loss(fresh,n//2)+loss(self.buffer[0],n//2))
            self.opt.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(self.eye.parameters(),self.r["grad_clip"],error_if_nonfinite=True)
            self.opt.step()
            self.steps+=1
        self.version+=1
        return dict(labels=self.labels,ready=True,version=self.version,steps=self.steps,error=float(error.detach()))

