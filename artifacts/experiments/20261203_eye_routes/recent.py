"""Hold the world fixed and vary only P1.6's immediately usable fine-record write."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

S = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.spatial")
E, M, D, TR, CH, DEV, A = S.E,S.M,S.D,S.TR,S.CH,S.DEV,S.A
OUT = Path(__file__).resolve().parent/"run"


def prefix_cache(den,x,code,prev,memory,fix):
    token,spatial=den.embed(x,memory,fix)
    c=den.conds(code,prev)
    u=torch.ones(token.shape[:2],device=token.device,dtype=torch.long)
    win,time=den._window(token.shape[1],u,u.bool(),token.device)
    kv=[]
    for blk in den.blocks:
        if blk.temporal:
            token,p=blk(token,c,time.expand(len(u),-1,-1),win,None,den.phys)
            kv.append(tuple(z[:,-den.window:] for z in p))
        else:
            token=blk(token,c,spatial,None,None,den.phys)[0]
    return {"t":token.shape[1],"kv":kv}


def panel(grids, labels, offsets):
    rng=np.random.default_rng(120388)
    hits=[]
    for e,g in enumerate(grids):
        grid=g["grid"][:256].reshape(-1,63)
        same=(g["pos"][:255]==g["pos"][1:256]).all(1)
        night=labels["s_light"][offsets[e]:offsets[e]+255]<.5
        occ=(grid[:255]==grid[1:])&np.isin(grid[:255],(1,3))
        ts,cells=np.nonzero(occ & (same&night)[:,None] & (np.arange(255)>=16)[:,None])
        if len(ts):
            i=rng.integers(len(ts))
            hits.append((e,int(ts[i]),int(cells[i])))
    return sorted(hits,key=lambda v:v[1])


@torch.no_grad()
def scores(model,cfg,episodes,rows):
    ep,t,cell=np.array(rows).T
    end=int(t.max())+2
    n=len(ep)
    rng=np.random.default_rng(120389)
    fix=CH.CENTRES[rng.integers(49,size=(n,end))].numpy()
    for i,(q,c) in enumerate(zip(t,cell)):
        fix[i,q:q+2]=CH.CENTRES[S.fixation(c)].numpy()
    chunk=D.gather(episodes,[[(int(e),i+1,j,*fix[i,j]) for j in range(end)] for i,e in enumerate(ep)])
    c=TR.tensors(chunk,DEV)
    b=torch.arange(n,device=DEV)
    ss=torch.as_tensor(t,device=DEV)
    q=ss+1
    with TR.autocast(DEV,cfg):
        obs=model.perception(c["frames"],c["fixation"])
        full=model.record
        rin,rst=full.scan(full.input(obs.p,obs.g,obs.fix),c["first"],full.zero(n,DEV))
        y,_=model.belief(model.belief.tokens(model.belief.percept_embed(obs,rst),c["reward"],c["terminated"],c["action"]),
                         model.belief.initial(n,DEV))
        bp=torch.cat([torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]],1)
        belief=model.belief.memory(bp)
        idx=q[:,None]+torch.arange(-8,0,device=DEV)
        x=tuple(z[b[:,None],idx] for z in obs.parts())
        k,tc=model.denoiser.k_max,cfg["edm"]["shortcut"]["context_signal"]
        gen=torch.Generator(device=DEV).manual_seed(120390)
        x=tuple(z*(tc/k)+(1-tc/k)*torch.randn(z.shape,device=DEV,generator=gen) for z in x)
        code=torch.full(idx.shape,M.shortcut_code(tc,k.bit_length()-1,k),device=DEV)
        cache=prefix_cache(model.denoiser,x,code,c["prev_action"][b[:,None],idx],
                             (belief[b[:,None],idx],rin[b[:,None],idx]),obs.fix[b[:,None],idx])
        f=obs.fix[b,ss]
        fine=obs.g[b,ss][:,None]
        blur=E.fovea(model.perception,E.blurred_crop(M.crop(c["frames"][b,ss],f),model.perception.acuity))[:,None]
        rec={}
        for key,g in (("fine",fine),("blur",blur),("none",torch.zeros_like(fine))):
            _,after=full.scan(full.input(obs.p[b,ss][:,None],g,f[:,None]),c["first"][b,ss,None],rin[b,ss])
            rec[key]=after
        torch.testing.assert_close(rec["fine"],rin[b,q,None],atol=0,rtol=0)
        n_coarse=full.size(cfg,coarse=True)
        assert all(torch.equal(z[...,:n_coarse],rec["fine"][...,:n_coarse]) for z in rec.values())
        f=obs.fix[b,q,None]
        dst=torch.as_tensor(cell,device=DEV)
        local=(M.window(f)[:,0]==dst[:,None]).long().argmax(1)
        pix=M.cell_pixels(M.crop(c["frames"][b,q],f[:,0])).float()/127.5-1
        target=tuple(z[b,q] for z in obs.parts())
        mean={}
        for key,rst1 in rec.items():
            draws=[]
            for seed in (120391,120392,120393):
                draw=M.sample(model.denoiser,[z.shape[1:] for z in target],c["prev_action"][b,q,None],
                              (belief[b,q,None],rst1),f,cache,cfg,torch.Generator(device=DEV).manual_seed(seed))
                reco=model.pixels.mean(model.tsp.reconstruct(draw[1][:,0],draw[2][:,0],M.window(f)[:,0])).float()
                coarse=(draw[0][:,0].float()-target[0].float()).square().mean(-1)
                dense=(draw[1][:,0].float()-target[1].float()).square().mean(-1)
                draws.append(torch.stack((coarse[b,dst],dense[b,local],(reco-pix).square().mean(-1)[b,local],
                                          coarse[:,:63].mean(1)),1).cpu().numpy())
            mean[key]=np.mean(draws,0)
    return mean


if __name__=="__main__":
    torch.set_num_threads(2)
    saved=torch.load(E.ROOT/"artifacts/experiments/20261120_p16/run/ckpt_10.pt",
                     map_location="cpu",mmap=True,weights_only=False)
    cfg=saved["cfg"]
    model=M.M0(cfg).to(DEV).eval()
    model.load_state_dict(saved["model"])
    assert model.record.fovea
    lab,eps,grids,offsets,_=E.readout_panel(cfg,False)
    bank=panel(grids,lab,offsets)
    out=[]
    for a in range(0,len(bank),4):
        out.append(scores(model,cfg,eps,bank[a:a+4]))
        print("recent",min(a+4,len(bank)),len(bank),torch.cuda.max_memory_allocated()/2**30,flush=True)
    values={k:np.concatenate([v[k] for v in out]) for k in out[0]}
    ep=np.array([r[0] for r in bank])
    panels=A.Panel(ep)
    result={}
    for alt in ("blur","none"):
        result[f"fine_vs_{alt}"]={k:panels.paired(values["fine"][:,i],values[alt][:,i],np.ones(len(ep),bool))
             for i,k in enumerate(("coarse_cell","fine_cell","rgb_cell","map"))}
    np.savez(OUT/"recent_rows.npz",ep=ep,**values)
    (OUT/"recent.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)
