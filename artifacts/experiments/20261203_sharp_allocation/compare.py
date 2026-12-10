"""Sharp location contrasts at matched optics, histories and targets."""
import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ARGS=sys.argv[1:]
sys.argv=sys.argv[:1]
Q=importlib.import_module("artifacts.experiments.20261203_past_glimpse_route.route")
R=importlib.import_module("artifacts.experiments.20261203_eye_routes.recent")
N=importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.near")
E,M,D,C,TR,DEV,A=Q.E,Q.M,Q.D,Q.C,Q.TR,Q.DEV,Q.A
OUT=Path(__file__).resolve().parent/"run"
N_ARMS=9
WIN=C.WIN.numpy()
MAP=np.flatnonzero((WIN<63).all(1))
DISJOINT=(WIN[:,None,:,None]!=WIN[None,:,None,:]).all((2,3))


def alternatives(w,rng):
    eligible=np.flatnonzero(DISJOINT[w])
    return [int(w),*rng.choice(eligible,2,replace=False).tolist()]


def chooser(cfg, head, raw, obs):
    h=cfg["fixation"]["chooser"]["history"]
    x,target=C.inputs(obs.p.float(),obs.v.float(),raw,8,h)
    a,b=head(x),head((x[0],x[1],torch.zeros_like(x[2])))
    win=C.WIN.to(DEV)
    p=C.policy((a-b).square().sum(-1)[:,win].sum(-1),(target-a).square().sum(-1)[:,win].sum(-1),
               cfg["fixation"]["chooser"])
    return p.argmax(1).reshape(len(raw["first"]),-1).cpu().numpy()


def panel(group,cfg,smoke):
    if group=="regular":
        labels,episodes,grids,offsets,n=E.readout_panel(cfg,smoke)
        requests=[[(t,-1,0) for t in range(16,248,16)] for e in episodes]
        for e,g in enumerate(grids):
            lights=labels["s_light"][offsets[e]:offsets[e]+256]
            for t in range(16,248,16):
                occ=np.isin(g["grid"][t].reshape(-1),(1,3))
                count=occ[WIN[MAP]].sum(1)
                if lights[t]<.5 and count.max()>0:
                    requests[e].append((t,int(MAP[count.argmax()]),1))
        return episodes,requests,grids
    episodes,bank,_=N.make_bank()
    rng=np.random.default_rng(120421)
    order=[]
    for flag in (False,True):
        ix=[]
        for e,t,w in bank:
            ep=episodes[e]
            reward=D.RP.episode_fields(ep.shard,ep.slot)["rewards"][t]
            if bool(reward<-.025)==flag:
                ix.append((e,t,w))
        order.extend(ix[i] for i in rng.choice(len(ix),min(96,len(ix)),replace=False))
    used=sorted({e for e,_,_ in order})
    if smoke: used=used[:2]
    seq=[[] for _ in used]
    local={e:i for i,e in enumerate(used)}
    for e,t,w in order:
        if e in local:
            seq[local[e]].append((t,w,2))
    return [episodes[i] for i in used],seq,None


def expand(z,k=N_ARMS):
    return z.repeat_interleave(k,0)


def postlook(model,data,obs,rst,hist,repeated,t,fix,g):
    percept=M.Percept(obs.p[repeated,t],g,obs.v[repeated,t],fix)
    emb=model.belief.percept_embed(percept,rst[repeated,t])
    tok=model.belief.tokens(emb[:,None],*(data[k][repeated,t,None] for k in ("reward","terminated","action")))
    q,_=model.belief(tok,M.carry_rows(hist,repeated))
    future=q[:,1]
    features=model.outcome.features(future,None)
    return future,features,percept


def scan_reward(model,data,obs,rst,hist,at,t):
    """All legal sharp looks for the fixed and shuffled policy controls only."""
    fix=C.CENTRES.to(DEV).repeat(len(at),1)
    repeated=expand(at,len(WIN))
    fine=E.fovea(model.perception,M.crop(data["frames"][repeated,t],fix))
    _,h,_=postlook(model,data,obs,rst,hist,repeated,t,fix,fine)
    nll=-model.outcome.reward_logp(h,data["reward"][repeated,t+1])
    return dict(reward_grid=nll.reshape(len(at),len(WIN)).float().cpu().numpy())


@torch.no_grad()
def compare(model,cfg,data,obs,rin,rst,bp,hist,ctx,at,t,ws,draw_seed):
    den=model.denoiser
    n=len(at)
    shape=tuple(z.shape[2:] for z in obs.parts())
    seed=torch.Generator(device=DEV).manual_seed(draw_seed)
    fix=C.CENTRES[ws.reshape(-1)].to(DEV)
    frame=data["frames"][at,t].repeat_interleave(3,0)
    px=M.crop(frame,fix)
    fine=E.fovea(model.perception,px)
    blur=E.fovea(model.perception,E.blurred_crop(px,model.perception.acuity))
    g=torch.stack((fine,blur,torch.zeros_like(fine)),1).flatten(0,1)
    actual=fix.repeat_interleave(3,0)
    repeated=expand(at)
    assert len(g)==len(repeated)
    future,h,obs_t=postlook(model,data,obs,rst,hist,repeated,t,actual,g)
    forecast=-model.outcome.reward_logp(h,data["reward"][repeated,t+1])
    fore3=-model.outcome.ahead_logp(h,data["reward"][repeated,t+3],3)
    risk=model.outcome.bin_logp(h)[...,model.outcome.bin_value<-.025].logsumexp(-1).exp()

    # Enter the same actual source frame into each fork. The source crop and
    # its fixation vary, and all arms receive the very same latent noise.
    kv={"t":ctx["t"],"kv":[tuple(expand(z) for z in pair) for pair in ctx["kv"]]}
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    src=(obs_t.p[:,None],g[:,None],obs_t.v[:,None])
    src=tuple((1-tc/k)*expand(torch.randn((n,1,*v),device=DEV,generator=seed))+(tc/k)*z
              for z,v in zip(src,shape))
    code=torch.full((len(g),1),M.shortcut_code(tc,k.bit_length()-1,k),device=DEV)
    _,keys=den.step(src,code,data["prev_action"][repeated,t,None],
                  (expand(bp[at,t,None]),expand(rin[at,t,None])),actual[:,None],kv)
    committed=den.commit(kv,keys)
    _,q_size,_=M.shortcut_ladder(cfg)
    code=torch.full((len(g),1),M.shortcut_code(0,q_size,k),device=DEV)
    fixed=expand(future[::N_ARMS])
    preds=[]
    target=obs.p[repeated,t+1].float()
    for _ in range(2):
        # The native first shortcut call, with a placeholder current glimpse.
        z=(expand(torch.randn((n,1,*shape[0]),device=DEV,generator=seed)),
           torch.zeros((len(g),1,*shape[1]),device=DEV),
           expand(torch.randn((n,1,*shape[2]),device=DEV,generator=seed)))
        val=[]
        for b in (future,fixed):
            out,_=den.step(z,code,data["prev_action"][repeated,t+1,None],
                       (model.belief.memory(b[:,None]),rin[repeated,t+1,None]),obs.fix[repeated,t+1,None],committed)
            val.append((out[0][:,0].float()-target).square().mean(-1).reshape(n,3,3,81))
        preds.append(torch.stack(val,1))
    return dict(mse=torch.stack(preds).mean(0).cpu().numpy(),
                nll=torch.stack((forecast,fore3),1).reshape(n,3,3,2).float().cpu().numpy(),
                risk=risk.reshape(n,3,3).float().cpu().numpy())


@torch.no_grad()
def run(group,smoke,reward_grid=False):
    torch.set_num_threads(2)
    cpu=DEV.type=="cpu"
    if cpu:
        if not reward_grid:
            raise ValueError("Use CPU only for the reward-grid control")
        ref=importlib.import_module("artifacts.experiments.20261203_eye_evidence_cpu.probe")
        M.FunctionalMamba3.forward=ref.REF.mamba3_cpu
    autocast=lambda: torch.autocast("cpu",dtype=torch.bfloat16) if cpu else TR.autocast(DEV,cfg)
    path=Q.OUT/"route/chooser/model_3000.pt"
    model,cfg,extra=E.load(path)
    Q.set_route(model,True)
    if group=="regular":
        teacher=C.Head(cfg["fixation"]["chooser"]["history"]).to(DEV).eval()
        teacher.load_state_dict(extra["controller"]["head"])
    episodes,req,grids=panel(group,cfg,smoke)
    rng=np.random.default_rng(120423)
    rows=[]
    print("cases",sum(map(len,req)),"episodes",len(req),flush=True)
    for a in range(0,len(req),4):
        eids=np.arange(a,min(a+4,len(req)))
        times=sorted({q[0] for e in eids for q in req[e]})
        end=max(times)+4
        w0=C.CENTRES[rng.integers(49,size=(len(eids),end))].numpy()
        raw=D.gather(episodes,[[(int(e),int(e)+1,t,*w0[j,t]) for t in range(end)] for j,e in enumerate(eids)])
        c=TR.tensors(raw,DEV)
        noise=torch.Generator(device=DEV).manual_seed(120424+a)
        with autocast():
            obs=model.perception(c["frames"],c["fixation"])
            rin,rst=model.record.scan(obs.p,c["first"],model.record.zero(len(eids),DEV))
            x=model.belief.tokens(model.belief.percept_embed(obs,rst),c["reward"],c["terminated"],c["action"])
            if not reward_grid:
                y,_=model.belief(x,model.belief.initial(len(eids),DEV))
                b=model.belief.memory(torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1))
        choices=chooser(cfg,teacher,raw,obs) if group=="regular" else None
        carry=model.belief.initial(len(eids),DEV)
        prev=0
        with autocast():
            for t in times:
                _,carry=model.belief(x[:,2*prev:2*t],carry)
                prev=t
                active=[(j,e,w if w>=0 else int(choices[j,t-8]),k) for j,e in enumerate(eids)
                        for tt,w,k in req[e] if tt==t]
                for i in range(0,len(active),4):
                    aa=active[i:i+4]
                    at=torch.tensor([s[0] for s in aa],device=DEV)
                    chosen=[s[2] for s in aa]
                    ws=np.asarray([alternatives(u,rng) for u in chosen])
                    if reward_grid:
                        ans=scan_reward(model,c,obs,rst,carry,at,t)
                    else:
                        den=model.denoiser
                        k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
                        fix=obs.fix[at,t-8:t]
                        inp=tuple((1-tc/k)*torch.randn(z[at,t-8:t].shape,device=DEV,generator=noise)
                                  +(tc/k)*z[at,t-8:t] for z in obs.parts())
                        code=torch.full(fix.shape[:2],M.shortcut_code(tc,k.bit_length()-1,k),device=DEV)
                        cache=R.prefix_cache(den,inp,code,c["prev_action"][at,t-8:t],(b[at,t-8:t],rin[at,t-8:t]),fix)
                        ans=compare(model,cfg,c,obs,rin,rst,b,carry,cache,at,t,ws,120430+31*a+t+i)
                    if grids is None:
                        # The enriched selector chose a window around known danger.
                        # Only score its common nine-cell crop region for local visual loss.
                        relevant=np.zeros((len(aa),81),bool)
                        np.put_along_axis(relevant,WIN[ws[:,0]],True,axis=1)
                    else:
                        relevant=[]
                        for j,e,w,kind in aa:
                            present=np.r_[np.isin(grids[e]["grid"][t].reshape(-1),(1,3)),np.zeros(18,bool)]
                            relevant.append(present&np.isin(np.arange(81),WIN[w]))
                        relevant=np.asarray(relevant)
                    ans.update(ep=np.array([s[1] for s in aa]),t=np.full(len(aa),t),k=np.array([s[3] for s in aa]),
                               negative=(c["reward"][at,t+1]<-.025).cpu().numpy(),windows=ws,local=relevant)
                    rows.append(ans)
        if a%16==0 or a+len(eids)==len(req):
            print(group,a+len(eids),len(req),0 if cpu else torch.cuda.max_memory_allocated()/2**30,flush=True)
    z={k:np.concatenate([d[k] for d in rows]) for k in rows[0]}
    name=group+("_reward_grid" if reward_grid else "")+("_cpu" if cpu else "")+("_smoke" if smoke else "")
    np.savez(OUT/f"{name}.npz",**z)
    print(name,len(z["ep"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("panel",choices=("regular","enriched"))
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--reward-grid",action="store_true")
    args=p.parse_args(ARGS)
    run(args.panel,args.smoke,args.reward_grid)
