"""Test the branch store's short episode age at inference, with common recent evidence."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.world import load_world

from .first_step import P, coarse
from .pairing import A, PANEL, SCORE, V2, V3, interval


@torch.inference_mode()
def warm_short(model,cfg,episodes,i,end,length):
    den=model.denoiser
    start=end-length
    k=den.k_max
    cs=cfg["edm"]["shortcut"]["context_signal"]
    seed=22518+331*i
    fix=D.fixation_prior(np.random.default_rng(seed),(end,))[start:]
    data=T.tensors(D.gather(episodes,[[(i,1,t,*f) for t,f in zip(range(start,end),fix)]]),torch.device("cpu"))
    data["first"][:,0]=True
    data["prev_action"][:,0]=-1
    obs=model.perception(data["frames"],data["fixation"])
    # Recreate the chunks' Gaussian draws without re-encoding any discarded frames.
    shapes=[p.shape[2:] for p in obs.parts()]
    pieces=[]
    g=torch.Generator().manual_seed(seed)
    pts=sorted({0,*range(64,end,64),end})
    for a,b in zip(pts[:-1],pts[1:]):
        noise=tuple(torch.randn((1,b-a,*s),generator=g) for s in shapes)
        if b>start:
            pieces.append(tuple(z[:,max(0,start-a):] for z in noise))
    n=tuple((1-cs/k)*torch.cat(chunks,1)+cs/k*x for chunks,x in zip(zip(*pieces),obs.parts()))
    zero=model.record.zero(1)
    raw_rows,raw=model.record.scan(obs.p,data["first"],zero)
    if cfg["record"].get("noisy_denoiser"):
        noisy_rows,noisy=model.record.scan(n[0],data["first"],zero)
    else:
        noisy_rows,noisy=raw_rows,raw
    embed=model.belief.percept_embed(obs,raw)
    tokens=model.belief.tokens(embed,data["reward"],data["terminated"],data["action"])
    y,carry=model.belief(tokens,model.belief.initial(1))
    b_pred=torch.cat((torch.zeros_like(y[:,:1]),y[:,1::2][:,:-1]),1)
    width=den.window*sum(b.temporal for b in den.blocks)
    cut=lambda x:x[:,-width:]
    prev=cut(data["prev_action"])
    code=torch.full_like(prev,M.shortcut_code(cs,k.bit_length()-1,k))
    cache=P.prefill(den,tuple(map(cut,n)),code,prev,(model.belief.memory(cut(b_pred)),cut(noisy_rows)),cut(obs.fix))
    return cache,carry,y[:,-1:],raw[:,-1],noisy[:,-1],tuple(shapes)


def directions(panel,tape):
    anchor,truth=SCORE.starts_and_targets(panel,("turn","straight"))
    res={}
    for arm in ("turn","straight"):
        d=SCORE.delta(tape[arm],anchor)
        target=SCORE.delta(truth[arm][:,0,:2],anchor)
        res[arm]=np.isfinite(d).all(-1)&(SCORE.norm(d)>=1.5)&(SCORE.aim(d,target)>=.85)
    res["both"]=res["turn"]&res["straight"]
    return res


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="ckpt_10",choices=("ckpt_05","ckpt_10"))
    a=parser.parse_args()
    torch.set_num_threads(2)
    t0=perf_counter()
    panel=json.loads(PANEL.read_text())
    predictions={}
    for name,run in (("v3",V3),("v2",V2)):
        model,cfg=load_world(run/"world"/f"{a.tag}.pt",torch.device("cpu"))
        tracker=P.DIAG.Tracker().eval()
        tracker.load_state_dict(torch.load(run/"diagnose/readers.pt",weights_only=True,map_location="cpu")["tracker"])
        eps=D.load_split(cfg)["dev"]
        saved={arm:[] for arm in ("turn","straight")}
        for j in range(0,len(panel["trials"]),8):
            group=panel["trials"][j:j+8]
            warm=[warm_short(model,cfg,eps,r["source_index"],r["frame"],48) for r in group]
            for arm in saved:
                commands=[r["branches"][arm]["keys"][0] for r in group]
                with torch.inference_mode():
                    values=[tracker.read(coarse(model,cfg,warm,commands,seed+j,False))[0].numpy()
                            for seed in (22631,22643)]
                saved[arm].append(np.stack(values))
        predictions[name]={k:np.concatenate(v,1) for k,v in saved.items()}
        print(name,"short prefixes done",round(perf_counter()-t0),flush=True)
    dest="short_prefix.npz" if a.tag=="ckpt_10" else f"short_prefix_{a.tag}.npz"
    np.savez(A/dest,**{f"{name}_{arm}":z for name,t in predictions.items() for arm,z in t.items()})


if __name__=="__main__":
    main()
