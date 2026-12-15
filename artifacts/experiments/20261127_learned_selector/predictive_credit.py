"""Learn replacement-frame utility with the original FrameScore and a frozen reader."""
import json, os, sys
import numpy as np
import torch
import probe as A

W, FR, DEV = A.W,A.FR,A.DEV
TR, D, M, PR, S2 = W.TR,W.D,W.M,W.PR,W.S2
FRAME_FIELDS = ("content","fth","facts","kok","frames","fok")
CHUNKS=int(os.environ.get("UTILITY_CHUNKS","24"))
N=5
K=4
PROPOSE=torch.Generator(device=DEV).manual_seed(31132)


@torch.no_grad()
def pins(mem, score, b, t, xq, belief, k, explore=0, gen=None, unc_now=None):
    f,ok,mc=mem.facts(b,t,xq,max(int(t.max()),1),unc_now,memcell=True)
    if f.shape[1] < 8:
        return FR.FrameMemory.fetch(mem,score,b,t,xq,belief,k,explore,gen,unc_now)
    s=score(f,belief).masked_fill(~ok,-torch.inf)
    top=f.shape[1]-1-s.flip(-1).argsort(descending=True,stable=True)[:,:K]
    free=ok.clone().scatter_(1,top,False)
    chosen=[top]
    # Proposal sources expose alternatives. Only prediction error supplies labels.
    for priority in (f[...,0],f[...,5],torch.rand(s.shape,generator=PROPOSE,device=DEV),f[...,6]):
        ix=priority.masked_fill(~free,-torch.inf).argmax(1,keepdim=True)
        chosen.append(torch.where(torch.gather(free,1,ix),ix,top[:,3:4]))
        free=free.scatter(1,ix,False)
    fr=torch.cat(chosen,1)
    vok=torch.gather(ok,1,fr)
    fr=torch.where(vok,fr,0)
    cu,pos,show=mem.content(b,fr,vok)
    return {"content":cu.half(),"fth":pos.float(),"facts":torch.gather(f,1,fr[...,None].expand(-1,-1,FR.NF)),
            "kok":show,"xq":xq.float(),"belief":belief.half(),"frames":fr,"fok":vok,"memcell":mc}


@torch.no_grad()
def credit(den,cfg,x0,prev_action,memory,fix,episode,valid,prefix,epids,rng,saved):
    pin, motion = den.place_input,den.motion_input
    good = (pin["fok"][:,:,3:].all(-1) & valid).cpu().numpy() & (epids>=0)
    choices=[(b,t) for b in range(len(epids)) for t in range(prefix+2,epids.shape[1],5) if good[b,t]]
    if not choices:
        return
    b,t=(torch.tensor(z,device=DEV) for z in zip(*choices))
    win=t[:,None]+torch.arange(-prefix,1,device=DEV)
    get=lambda a:a[b[:,None],win]
    n=len(b)
    x=[get(z) for z in x0]
    mem=tuple(get(z) for z in memory) if isinstance(memory,tuple) else get(memory)
    pa,ep,fx,va=[get(z) for z in (prev_action,episode,fix,valid)]
    sc=cfg["edm"]["shortcut"]
    k=sc["k_max"]
    step=k.bit_length()-1
    level=torch.full((n,prefix+1),sc["context_signal"],device=DEV,dtype=torch.long)
    rep=lambda z:z.repeat((N,)+(1,)*(z.ndim-1))
    alt_pin={}
    for key,val in pin.items():
        q=get(val)
        if key not in FRAME_FIELDS:
            alt_pin[key]=rep(q)
            continue
        variants=[]
        for alt in range(N):
            v=q[:,:,:K].clone()
            v[:,-1,-1]=q[:,-1,3+alt]
            variants.append(v)
        alt_pin[key]=torch.cat(variants)
    den.place_input=alt_pin
    den.motion_input=rep(get(motion))
    losses=[]
    try:
        for target_signal in (0,k//4):
            noise=[torch.randn(z.shape,device=DEV,generator=rng) for z in x]
            sig=level.clone()
            sig[:,-1]=target_signal
            frac=sig.float()/k
            bcast=lambda z,y:z.reshape(*z.shape,*[1]*(y.ndim-2))
            zn=tuple((1-bcast(frac,a))*v+bcast(frac,a)*a for a,v in zip(x,noise))
            code=rep(M.shortcut_code(sig,torch.full_like(sig,step),k))
            with TR.autocast(DEV,cfg):
                out=den(tuple(rep(z) for z in zn),(code,code),rep(pa),
                        tuple(rep(z) for z in mem) if isinstance(mem,tuple) else rep(mem),
                        rep(fx),rep(ep),rep(va))
            loss=(out[0][:,-1].float()-rep(x[0][:,-1].float())).square().mean((-1,-2))
            losses.append(loss.reshape(N,n).T)
    finally:
        den.place_input,den.motion_input=pin,motion
    scores=torch.stack(losses,1).cpu()
    feat,belief,ids=(pin["facts"][b,t,3:].cpu(),pin["belief"][b,t].cpu(),pin["frames"][b,t,3:].cpu())
    for i,(bi,ti) in enumerate(choices):
        if ids[i].unique().numel()>=3:
            saved.append({"facts":feat[i],"belief":belief[i],"loss":scores[i],"frames":ids[i],"episode":int(epids[bi,ti])})


def collect():
    torch.manual_seed(482)
    W.RUN=A.SPLIT
    model,cfg,parts=W.load_world(2000)
    den=model.denoiser
    model.gaze_forecast=None
    dirs=cfg["data"]; pre=dirs["context_prefix"]
    ck=torch.load(S2.P15,map_location=DEV,weights_only=False)
    episodes=D.load_split(cfg)["train"]
    streams=PR.PosStreams(episodes,dirs["streams"],pre,seed=ck["world_seed"],targets_offsets=D.frame_offsets(episodes))
    streams.load_state(ck["streams"])
    spos,start=PR.label_positions(episodes)
    carry,cache,record=ck["carry"],ck["cache"].to(DEV),ck["record"].to(DEV)
    sb=FR.ChunkMemory(parts,dirs["streams"],episodes,spos,start,W.belief_dim(cfg))
    sb.mem.fetch=lambda *a,**kw:pins(sb.mem,*a,**kw)
    old_loss=M.shortcut_loss
    saved=[]
    rng=torch.Generator(device=DEV).manual_seed(194229)
    for u in range(CHUNKS+4):
        batch=streams.next(64)
        with torch.no_grad(),TR.autocast(DEV,cfg):
            Pc=model.perception(torch.as_tensor(batch["frames"],device=DEV),torch.as_tensor(batch["fixation"],device=DEV))
        bel=W.beliefs(model,batch,carry,cache,record,cfg,np.array_split(np.arange(dirs["streams"]),W.BELIEF_GROUPS),Pc)
        pin,motion=sb.feats(batch,Pc,bel,den.mem_score,PROPOSE)
        del Pc, bel
        for rr in np.array_split(np.arange(dirs["streams"]),8):
            epids=batch["ep_index"][rr]
            den.place_input=W.select(pin,torch.as_tensor(rr,device=DEV))
            den.motion_input=motion[rr]
            def supervised(d,x0,prev_action,memory,fix,episode,valid,*a,**kw):
                if u>=4:
                    credit(d,cfg,x0,prev_action,memory,fix,episode,valid,pre,epids,rng,saved)
                return torch.zeros_like(valid,dtype=torch.float32)
            M.shortcut_loss=supervised
            try:
                with torch.no_grad():
                    _,c,cv,rv=TR.p1_losses(model,D.select(batch,rr),M.carry_rows(carry,rr),cache[rr],
                                          None,cfg,np.zeros(len(rr),bool),ck["state"]["update"]+u,None,record[rr],None)
                M.carry_put(carry,rr,c)
                cache[rr],record[rr]=cv,rv
            finally:
                M.shortcut_loss=old_loss
        den.place_input=den.motion_input=None
        if (u+1)%4==0 or u==CHUNKS+3:
            print("chunks",u+1,"measured requests",len(saved),flush=True)
            torch.save(saved,A.OUT/"predictive_bank.pt")


def fit():
    data=torch.load(A.OUT/"predictive_bank.pt",map_location="cpu",weights_only=True)
    X,B,Y,ids=(torch.stack([r[k] for r in data]).to(DEV) for k in ("facts","belief","loss","frames"))
    episode=torch.tensor([r["episode"] for r in data],device=DEV)
    tr=torch.where(episode%5!=0)[0]; te=torch.where(episode%5==0)[0]
    assert len(tr) and len(te)
    y=Y.mean(1)
    valid=~(ids[:,:,None]==ids[:,None,:]).tril(-1).any(-1)
    rank=FR.FrameScore(B.shape[-1]).to(DEV)
    st=torch.load(A.SPLIT/"denoiser_2000.pt",map_location=DEV,weights_only=False)
    base={k.removeprefix("mem_score."):v for k,v in st["read"].items() if k.startswith("mem_score.")}
    original=FR.FrameScore(B.shape[-1]).to(DEV)
    original.load_state_dict(base)
    rank.load_state_dict(base)
    opt=torch.optim.AdamW(rank.parameters(),lr=0.002)
    torch.manual_seed(994)
    scale=float((y-y[:,:1]).abs()[tr][valid[tr]].quantile(.70).clamp_min(1e-5))
    # A request where swaps make no measurable difference supplies no
    # ranking information. Weight by the loss spread, with a cap on leverage.
    best = y.masked_fill(~valid, torch.inf).amin(-1)
    worst = y.masked_fill(~valid, -torch.inf).amax(-1)
    weights = ((worst-best)/scale).clamp(max=8)
    for i in range(28):
        for ix in tr[torch.randperm(len(tr),device=DEV)].split(256):
            prior=rank(X[ix],B[ix]).masked_fill(~valid[ix],-1e8)
            target=(-(y[ix]-y[ix,:1])/scale).clamp(-12,12).masked_fill(~valid[ix],-1e8)
            ce=-(target.softmax(-1)*prior.log_softmax(-1)).sum(-1)
            loss=(ce*weights[ix]).sum()/weights[ix].sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if i in (0,7,15,27):
            print("epoch",i,"loss",float(loss.detach()),flush=True)
    torch.save({"weights":rank.state_dict(),"belief_dim":B.shape[-1]},A.OUT/"utility_selector.pt")
    out={"total":len(episode),"fit":len(tr),"validation":len(te),"heldout_episodes":int(episode[te].unique().numel()),"temperature":scale}
    with torch.no_grad():
        for k,s in (("shared",original(X[te],B[te])),("predictive",rank(X[te],B[te])),
                    ("geometry_control",X[te,:,0].float()),("original_fourth",torch.zeros_like(y[te]))):
            pick=s.masked_fill(~valid[te],-torch.inf).argmax(-1)
            loss=y[te].gather(-1,pick[:,None]).squeeze(-1)
            oracle=y[te].masked_fill(~valid[te],torch.inf).amin(-1)
            d=(loss-y[te,0]).cpu().numpy()
            ee=episode[te].cpu().numpy()
            u=np.unique(ee)
            sums=np.array([d[ee==e].sum() for e in u]); counts=np.array([(ee==e).sum() for e in u])
            ix=np.random.default_rng(147).integers(len(u),size=(3000,len(u)))
            paired=sums[ix].sum(1)/counts[ix].sum(1)
            out[k]={"loss":float(loss.mean()),"delta_vs_original_fourth":float(d.mean()),
                    "delta_episode_ci95":np.quantile(paired,[.025,.975]).tolist(),
                    "hit_oracle":float((loss==oracle).float().mean()),"regret":float((loss-oracle).mean())}
    (A.OUT/"utility_holdout.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    {"collect":collect,"fit":fit}[sys.argv[1]]()
