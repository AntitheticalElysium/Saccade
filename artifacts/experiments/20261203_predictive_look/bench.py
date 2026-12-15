"""Frozen Craftax prediction-value pairs for one look, scored on a common future."""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch

ARGS = sys.argv[1:]
sys.argv = sys.argv[:1]
R = importlib.import_module("artifacts.experiments.20261203_past_glimpse_route.route")
RC = importlib.import_module("artifacts.experiments.20261203_eye_routes.recent")
E,M,D,C,TR,DEV = R.E,R.M,R.D,R.C,R.TR,R.DEV
OUT = Path(__file__).resolve().parent / "run"
PATH = R.OUT / "route/chooser/model_3000.pt"
LENGTH = 256


def panel(cfg, split, smoke=False):
    if split == "dev":
        _, eps, _, _, _ = E.readout_panel(cfg, False)
    else:
        train = [e for e in D.load_split(cfg)["train"] if e.T >= LENGTH]
        order = np.random.default_rng(120396).permutation(len(train))[:120]
        eps = [train[i] for i in (order[:64] if split=="train" else order[96:])]
    if smoke:
        eps = eps[:2]
    rng = np.random.default_rng({"train":120491,"val":120492,"dev":120493}[split])
    rows=[]
    for i,e in enumerate(eps):
        reward=D.RP.episode_fields(e.shard,e.slot)["rewards"][:LENGTH-1].numpy()
        regular=np.arange(16,LENGTH-1,32)
        negative=np.flatnonzero(reward<-.025)
        negative=np.setdiff1d(negative[negative>=16],regular)
        extra=rng.choice(negative,min(3,len(negative)),replace=False)
        times=np.sort(np.r_[regular,extra])
        if smoke:
            times=times[:2]
        rows.extend((i,int(t),int(t in regular),int(reward[t]<-.025),int(rng.integers(49))) for t in times)
    return eps,np.asarray(rows),C.CENTRES[rng.integers(49,size=(len(eps),LENGTH))].numpy()


def load():
    model,cfg,ck = E.load(PATH)
    R.set_route(model,True)
    teacher = C.Head(cfg["fixation"]["chooser"]["history"]).eval().to(DEV)
    teacher.load_state_dict(ck["controller"]["head"])
    return model,cfg,teacher


def observations(model, data):
    obs=model.perception(data["frames"],data["fixation"])
    assert not model.record.fovea
    rin,rst=model.record.scan(obs.p,data["first"],model.record.zero(len(obs.p),DEV))
    x=model.belief.tokens(model.belief.percept_embed(obs,rst),*(data[k] for k in ("reward","terminated","action")))
    init=model.belief.initial(len(obs.p),DEV)
    y,_=model.belief(x,init)
    past=model.belief.memory(torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]),1))
    return obs,rin,rst,x,past,init


def read_tokens(tokens):
    """The same crop footprint that one action will request."""
    cells=C.WIN.to(tokens.device)
    centers=cells[:,4]
    return torch.cat((tokens[...,centers,:],tokens[...,cells,:].mean(-2)),-1)


def chooser_prob(teacher,cfg,obs,raw):
    x,target=C.inputs(obs.p,obs.v,raw,8,cfg["fixation"]["chooser"]["history"])
    a=teacher(x)
    b=teacher((x[0],x[1],torch.zeros_like(x[2])))
    cells=C.WIN.to(DEV)
    p=C.policy((a-b).square().sum(-1)[:,cells].sum(-1),(target-a).square().sum(-1)[:,cells].sum(-1),
               cfg["fixation"]["chooser"])
    return p.reshape(len(obs.p),-1,49)


def score(model,cfg,data,obs,rin,rst,past,hist,at,t,probe,seed,check,full=False,windows=None):
    den=model.denoiser
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    gen=torch.Generator(device=DEV).manual_seed(int(seed))
    def context(x):
        return x*(tc/k)+torch.randn(x.shape,device=DEV,generator=gen)*(1-tc/k)
    take=lambda z:z[at,t-8:t]
    cc=M.shortcut_code(tc,k.bit_length()-1,k)
    ctx=RC.prefix_cache(den,tuple(context(take(z)) for z in obs.parts()),
                        torch.full((len(at),8),cc,device=DEV),take(data["prev_action"]),
                        (take(past),take(rin)),take(obs.fix))
    p0,v0=(context(z[at,t,None]) for z in (obs.p,obs.v))
    src_gnoise=context(torch.zeros_like(obs.g[at,t,None]))
    code=torch.full((len(at),1),cc,device=DEV)
    prev=data["prev_action"][at,t,None]
    m0=(past[at,t,None],rin[at,t,None])
    seen=[]
    hook=den.final_norm.register_forward_hook(lambda _,a,y:seen.append(y[:,0,:M.N].clone()))
    try:
        den.step((p0,src_gnoise,v0),code,prev,m0,obs.fix[at,t,None],ctx)
    finally:
        hook.remove()
    features=read_tokens(seen[0])

    if full:
        gen.manual_seed(int(seed)+21277)
    pf,vf=(context(z[at,t+1,None]) for z in (obs.p,obs.v))
    gq=torch.randn(obs.g[at,t+1,None].shape,device=DEV,generator=gen)
    ladder,step,delta=M.shortcut_ladder(cfg)
    focus=C.CENTRES.to(DEV)[probe]
    truth=M.cell_pixels(M.crop(data["frames"][at,t+1],focus))
    cells=M.window(focus)
    result=[]
    candidates=torch.arange(49,device=DEV) if windows is None else windows
    for ws in candidates.split(17):
        n=len(ws)
        spread=lambda z:z.repeat_interleave(n,0)
        r=spread(at)
        w=C.CENTRES.to(DEV)[ws].repeat(len(at),1)
        g=E.fovea(model.perception,M.crop(data["frames"][r,t],w))
        cur=M.Percept(obs.p[r,t],g,obs.v[r,t],w)
        emb=model.belief.percept_embed(cur,rst[r,t])
        tok=model.belief.tokens(emb[:,None],*(data[j][r,t,None] for j in ("reward","terminated","action")))
        b,_=model.belief(tok,M.carry_rows(hist,r))
        b=b[:,1:2]
        head=model.outcome.features(b[:,0],None)
        reward=model.outcome.reward_logp(head,data["reward"][r,t+1])

        keep={"t":ctx["t"],"kv":[tuple(spread(z) for z in pair) for pair in ctx["kv"]]}
        _,update=den.step((spread(p0),spread(src_gnoise)+(tc/k)*g[:,None],spread(v0)),spread(code),
                          spread(prev),tuple(spread(z) for z in m0),w[:,None],keep)
        if check:
            # The first temporal block's current physical keys cannot read
            # the candidate's own glimpse. Check against another sharp crop.
            a=update[0][0][:,0].index_select(-2,den.phys).reshape(len(at),n,*update[0][0].shape[2:3],len(den.phys),-1)
            torch.testing.assert_close(a,a[:,:1].expand_as(a),atol=0,rtol=0)
        keep=den.commit(keep,update)
        qcode=torch.full_like(spread(code),M.shortcut_code(0,step,k))
        saved=[] if full else None
        prev1=data["prev_action"][r,t+1,None]
        fix1=spread(focus)[:,None]
        output,_=den.step((spread(pf),spread(gq),spread(vf)),(spread(code),qcode),prev1,
                          (model.belief.memory(b),rin[r,t+1,None]),fix1,keep,saved)
        v=obs.v[r,t+1]
        dst=spread(cells)
        def logpx(g):
            h=model.tsp.reconstruct(g[:,0],v,dst)
            return -M.pixel_nll(*model.pixels(h,v,dst),spread(truth)).mean((-1,-2))
        terms=[reward,logpx(output[1])]
        if full:
            g=spread(gq)
            val=output[1]
            clamp=cfg["perception"]["periphery"]["tanh_clamp"]
            for i,(level,tau) in enumerate(ladder):
                if i:
                    qcode=torch.full_like(qcode,M.shortcut_code(level,step,k))
                    val=den.glimpse_step(g,qcode,prev1,fix1,keep,saved)
                g=g+delta*(val.float().clamp(-clamp,clamp)-g)/(1-tau)
            terms.append(logpx(g))
        result.append(torch.stack(terms,-1).reshape(len(at),n,len(terms)))
    return features,torch.cat(result,1)


@torch.no_grad()
def build(split,smoke=False,full=False):
    model,cfg,teacher=load()
    eps,rows,windows=panel(cfg,split,smoke)
    original_target=rows[:,4].copy()
    if full:
        rows[:,4]=np.random.default_rng(120519).integers(49,size=len(rows))
    width=model.denoiser.W
    x=np.empty((len(rows),49,2*width),np.float16)
    y=np.empty((len(rows),49,3 if full else 2),np.float32)
    baseline=np.empty((len(rows),49),np.float32)
    for a in range(0,len(eps),4):
        ids=list(range(a,min(a+4,len(eps))))
        subset=np.flatnonzero(np.isin(rows[:,0],ids))
        end=int(rows[subset,1].max()+2)
        raw=D.gather(eps,[[(e,e+1,t,*windows[e,t]) for t in range(end)] for e in ids])
        data=TR.tensors(raw,DEV)
        with TR.autocast(DEV,cfg):
            obs,rin,rst,tokens,past,carry=observations(model,data)
        p=chooser_prob(teacher,cfg,obs,raw).cpu().numpy()
        last=0
        with TR.autocast(DEV,cfg):
            for t in sorted(set(rows[subset,1])):
                _,carry=model.belief(tokens[:,last*2:2*t],carry)
                last=t
                ix=subset[rows[subset,1]==t]
                at=torch.as_tensor(rows[ix,0]-a,device=DEV)
                target=torch.as_tensor(rows[ix,4],device=DEV)
                f,v=score(model,cfg,data,obs,rin,rst,past,carry,at,t,target,
                          120499+a*LENGTH+t,smoke,full)
                x[ix]=f.half().cpu().numpy()
                y[ix]=v.float().cpu().numpy()
                baseline[ix]=p[rows[ix,0]-a,t-8]
        if a%16==0 or a+len(ids)==len(eps):
            print(split,a+len(ids),len(eps),"rows",len(rows),"GiB",torch.cuda.max_memory_allocated()/2**30,flush=True)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    name=split+("_full" if full else "")+("_smoke" if smoke else "")
    np.savez(OUT/f"{name}.npz",features=x,value=y,chooser=baseline,rows=rows,
             original_target=original_target,sources=np.array([(e.shard,e.slot) for e in eps]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("train","val","dev"))
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--full",action="store_true")
    args=parser.parse_args(ARGS)
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    build(args.split,args.smoke,args.full)
