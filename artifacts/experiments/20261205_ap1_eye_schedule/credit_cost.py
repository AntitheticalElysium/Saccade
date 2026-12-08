"""Time sparse paired labels on resident real histories."""
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

B = importlib.import_module("artifacts.experiments.20261203_predictive_look.bench")
R = importlib.import_module("artifacts.experiments.20261204_eye_closed_replay.replay")
M,E,C,D,TR,DEV = B.M,B.E,B.C,B.D,B.TR,B.DEV
OUT = Path(__file__).resolve().parent / "run"


@torch.no_grad()
def labels(model,cfg,data,obs,rin,rst,past,carry,row,t,looks,probe,seed):
    den=model.denoiser
    k,tc=den.k_max,cfg["edm"]["shortcut"]["context_signal"]
    hist=t[:,None]+torch.arange(-8,0,device=DEV)
    gen=torch.Generator(device=DEV).manual_seed(seed)

    def diffuse(z, s=tc/k):
        return s*z + (1-s)*torch.randn(z.shape,device=DEV,generator=gen)

    pc=M.shortcut_code(tc,k.bit_length()-1,k)
    size,n=looks.shape
    repeat=lambda z:z.repeat_interleave(n,0)
    h=lambda z:z[row[:,None],hist]
    get=lambda z:z[row,t][:,None]
    next_=lambda z:z[row,t+1][:,None]
    rr,tt=repeat(row),repeat(t)
    context=B.RC.prefix_cache(den,tuple(diffuse(h(z)) for z in obs.parts()),
                             torch.full(hist.shape,pc,device=DEV),h(data["prev_action"]),
                             (h(past),h(rin)),h(obs.fix))
    ctx={"t":context["t"],"kv":[tuple(repeat(z) for z in a) for a in context["kv"]]}
    p,v=(diffuse(get(z)) for z in (obs.p,obs.v))
    g0=diffuse(torch.zeros_like(get(obs.g)))
    future_p,future_v=(diffuse(next_(z)) for z in (obs.p,obs.v))
    future_g=diffuse(next_(obs.g),0)
    centres=C.CENTRES.to(DEV)
    fix=centres[looks.flatten()]
    pixels=M.crop(data["frames"][rr,tt],fix)
    g=E.fovea(model.perception,pixels)
    cur=M.Percept(obs.p[rr,tt],g,obs.v[rr,tt],fix)
    token=model.belief.percept_embed(cur,rst[rr,tt])
    token=model.belief.tokens(token[:,None],*(data[name][rr,tt,None] for name in ("reward","terminated","action")))
    b,_=model.belief(token,M.carry_rows(carry,rr))
    out=model.outcome.features(b[:,1],None)
    reward=model.outcome.reward_logp(out,data["reward"][rr,tt+1])
    code=torch.full((size*n,1),pc,device=DEV)
    _,kv=den.step((repeat(p),repeat(g0)+(tc/k)*g[:,None],repeat(v)),code,repeat(get(data["prev_action"])),
                  (repeat(get(past)),repeat(get(rin))),fix[:,None],ctx)
    ctx=den.commit(ctx,kv)
    focus=centres[probe]
    cells=repeat(M.window(focus))
    _,step,_=M.shortcut_ladder(cfg)
    qcode=torch.full_like(code,M.shortcut_code(0,step,k))
    nxt=den.step(tuple(repeat(z) for z in (future_p,future_g,future_v)),(code,qcode),
                 repeat(next_(data["prev_action"])),(model.belief.memory(b[:,1:2]),repeat(next_(rin))),
                 repeat(focus)[:,None],ctx)[0][1]
    light=repeat(obs.v[row,t+1])
    truth=repeat(M.cell_pixels(M.crop(data["frames"][row,t+1],focus)))
    visual=-M.pixel_nll(*model.pixels(model.tsp.reconstruct(nxt[:,0],light,cells),light,cells),truth).mean((-1,-2))
    return torch.stack((reward,visual),-1).reshape(size,n,2)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    model,cfg,_=B.load()
    eps,_,looks=B.panel(cfg,"train")
    n=16
    eps=eps[:n]
    rng=np.random.default_rng(120561)
    tp=rng.integers(16,110,size=n)
    tape=D.gather(eps,[[(i,i+1,t,*looks[i,t]) for t in range(112)] for i in range(n)])
    data=TR.tensors(tape,DEV)
    row=torch.arange(n,device=DEV)
    t=torch.as_tensor(tp,device=DEV)
    with TR.autocast(DEV,cfg):
        obs,rin,rst,tokens,past,_=B.observations(model,data)
        carry=R.scatter_carry(model,tokens,tp)
    result={}
    for sites in (8,16):
        pr=torch.as_tensor(rng.integers(49,size=sites),device=DEV)
        ids=torch.as_tensor(np.stack([rng.permutation(49)[:8] for _ in range(sites)]),device=DEV)
        common=(model,cfg,data,obs,rin,rst,past,carry,row[:sites],t[:sites])
        with TR.autocast(DEV,cfg):
            ref=labels(*common,ids[:,:2],pr,11510)
            swapped=labels(*common,ids[:,:2].flip(1),pr,11510).flip(1)
            assert torch.isfinite(ref).all()
            torch.testing.assert_close(ref,swapped,rtol=.01,atol=.002)
        for nlook in (2,4,8):
            torch.cuda.reset_peak_memory_stats()
            dur=[]
            with TR.autocast(DEV,cfg):
                for i in range(18):
                    torch.cuda.synchronize()
                    now=time.perf_counter()
                    loss=labels(*common,ids[:,:nlook],pr,120575+i)
                    torch.cuda.synchronize()
                    dur.append(time.perf_counter()-now)
                assert torch.isfinite(loss).all()
            d=np.asarray(dur[4:])
            values=dict(median_ms=float(np.median(d)*1000),mean_ms=float(d.mean()*1000),
                        min_ms=float(d.min()*1000),max_ms=float(d.max()*1000),
                        peak_gib=float(torch.cuda.max_memory_allocated()/2**30))
            result[f"{sites}:{nlook}"]=values
            print(sites,nlook,values,flush=True)
            (OUT/"credit_cost.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
