"""Repeat first-frame control on CPU, and swap only v3's direct record at the anchor."""
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.world import load_world

from .pairing import A, PANEL, SCORE, V2, V3, interval

P=importlib.import_module("artifacts.experiments.20261206_saccade_cpu_cost.panels")


@torch.inference_mode()
def coarse(model,cfg,warms,commands,seed,use_raw):
    """The native sampler's physical cascade, ending before a current look can affect it."""
    cache,_,belief,raw,noisy,dims=P.stack_snaps(warms)
    den=model.denoiser
    gen=torch.Generator().manual_seed(seed)
    randn=lambda dim:torch.randn((len(warms),1,*dim),generator=gen)
    p,v=randn(dims[0]),randn(dims[2])
    placeholder=torch.zeros((len(warms),1,*dims[1]))
    memory=model.belief.memory(belief),(raw if use_raw else noisy)[:,None]
    action=torch.as_tensor(commands,dtype=torch.long)[:,None]
    fix=torch.ones(len(warms),1,2,dtype=torch.long)
    ladder,steps,delta=M.shortcut_ladder(cfg)
    clamp=cfg["perception"]["periphery"]["tanh_clamp"]
    for signal,tau in ladder:
        code=torch.full_like(action,M.shortcut_code(signal,steps,den.k_max))
        out,_=den.step((p,placeholder,v),code,action,memory,fix,cache)
        p=p+(out[0].float().clamp(-clamp,clamp)-p)/(1-tau)*delta
        v=v+(out[2].float().clamp(-clamp,clamp)-v)/(1-tau)*delta
    return p[:,0]


@torch.inference_mode()
def verify(model,cfg,warms,commands):
    cache,_,belief,_,noisy,dims=P.stack_snaps(warms)
    action=torch.as_tensor(commands,dtype=torch.long)[:,None]
    fix=torch.ones(len(warms),1,2,dtype=torch.long)
    memory=model.belief.memory(belief),noisy[:,None]
    seed=22623
    p=M.sample(model.denoiser,dims,action,memory,fix,cache,cfg,torch.Generator().manual_seed(seed))[0][:,0]
    torch.testing.assert_close(p,coarse(model,cfg,warms,commands,seed,False),atol=0,rtol=0)


def measure(panel,tracks):
    anchor,real=SCORE.starts_and_targets(panel,("turn","straight"))
    true={k:SCORE.delta(v[:,0,:2],anchor) for k,v in real.items()}
    report={}
    for mode,values in tracks.items():
        d={k:SCORE.delta(v,anchor) for k,v in values.items()}
        good={k:np.isfinite(vec).all(-1)&(SCORE.norm(vec)>=1.5)&(SCORE.aim(vec,true[k])>=.85) for k,vec in d.items()}
        pred=SCORE.delta(values["turn"],values["straight"])
        actual=SCORE.delta(real["turn"][:,0,:2],real["straight"][:,0,:2])
        projected=(pred*actual).sum(-1)/(actual**2).sum(-1)
        report[mode]={**good,"both":good["turn"]&good["straight"],"contrast":projected}
    tests={}
    for key,u,v in (("v3_minus_v2","v2","v3"),("v3_raw_minus_noisy","v3","v3_raw")):
        tests[key]={}
        for k in ("turn","straight","both","contrast"):
            udata,vdata=report[u][k],report[v][k]
            if k=="contrast":
                both=np.isfinite(udata)&np.isfinite(vdata)
                tests[key][k]={"matched_roots":int(both.any(0).sum()),
                               "delta":interval(np.divide(np.where(both,vdata-udata,0).sum(0),both.sum(0),
                                                          out=np.full(both.shape[1],np.nan),where=both.sum(0)>0))}
            else:
                tests[key][k]={"reference":np.mean(udata,axis=-1).tolist(),"candidate":np.mean(vdata,axis=-1).tolist(),
                               "delta":interval((vdata.astype(float)-udata).mean(0))}
    return tests


def main():
    torch.set_num_threads(2)
    panel=json.loads(PANEL.read_text())
    tapes={k:{arm:[] for arm in ("turn","straight")} for k in ("v2","v3","v3_raw")}
    batch=8
    t0=perf_counter()
    for name,run in (("v3",V3),("v2",V2)):
        model,cfg=load_world(run/"world/ckpt_10.pt",torch.device("cpu"))
        eps=D.load_split(cfg)["dev"]
        tracker=P.DIAG.Tracker().eval()
        tracker.load_state_dict(torch.load(run/"diagnose/readers.pt",weights_only=True,map_location="cpu")["tracker"])
        for j in range(0,len(panel["trials"]),batch):
            rows=panel["trials"][j:j+batch]
            warm=[]
            for row in rows:
                i,t=row["source_index"],row["frame"]
                assert eps[i].key==row["key"]
                warm.append(P.warm_game(model,cfg,eps,i,{t})[t])
            for arm in ("turn","straight"):
                commands=[r["branches"][arm]["keys"][0] for r in rows]
                if j==0 and arm=="turn":
                    verify(model,cfg,warm,commands)
                for mode in (("v3","v3_raw") if name=="v3" else ("v2",)):
                    with torch.inference_mode():
                        m=[tracker.read(coarse(model,cfg,warm,commands,seed+j,mode=="v3_raw"))[0].numpy()
                           for seed in (22631,22643)]
                    tapes[mode][arm].append(np.stack(m))
            print(name,j+len(rows),"/",len(panel["trials"]),"elapsed",round(perf_counter()-t0),flush=True)
        np.savez(A/f"first_{name}_partial.npz",**{f"{k}_{arm}":np.concatenate(v,1)
                 for k in tapes if k.startswith(name) for arm,v in tapes[k].items() if v})
    merged={k:{arm:np.concatenate(x,1) for arm,x in v.items()} for k,v in tapes.items()}
    report=measure(panel,merged)
    report["seconds"]=perf_counter()-t0
    report["handoff"]="Native sampler, CPU, same two noise draws per root and action, only queried direct record switched."
    report["checkpoint_sha256"]={name:T.file_sha256(path/"world/ckpt_10.pt") for name,path in (("v2",V2),("v3",V3))}
    (A/"cpu_first_step.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
