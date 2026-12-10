"""Correct current evidence and record, varying only Mamba's prior history."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

S = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.spatial")
Dg = importlib.import_module("artifacts.experiments.20261203_fine_memory_danger.danger")
N = Dg.N
E, M, D, C, DEV = N.E,N.M,N.D,N.CH,N.DEV
OUT = Path(__file__).resolve().parent/"run"


@torch.no_grad()
def evaluate(model,cfg):
    tape,episodes,windows=N.book(cfg,"dev")
    meta=Dg.labels(tape,"dev")
    scores=np.empty((len(tape["ep"]),3),np.float32)
    modes=("full","current_only","8_previous")
    for e in range(0,len(episodes),4):
        eids=np.arange(e,min(e+4,len(episodes)))
        raw=D.gather(episodes,[[(int(j),int(j)+1,t,*windows[j,t]) for t in range(256)] for j in eids])
        data=E.TR.tensors(raw,DEV)
        T=256
        with E.TR.autocast(DEV,cfg):
            obs=model.perception(data["frames"],data["fixation"])
            _,rec=model.record.scan(obs.p,data["first"],model.record.zero(len(eids),DEV))
            enc=model.belief.percept_embed(obs,rec)
            tokens=model.belief.tokens(enc,data["reward"],data["terminated"],data["action"])
            base=model.belief.initial(len(eids),DEV)
            state=base
            chosen=torch.where(torch.isin(tape["ep"],torch.from_numpy(eids))&(tape["kind"]==0))[0]
            old=0
            for t in tape["ts"][chosen].unique(sorted=True).tolist():
                _,state=model.belief(tokens[:,2*old:2*t],state)
                old=t
                sel=chosen[tape["ts"][chosen]==t]
                rr=(tape["ep"][sel]-e).to(DEV)
                assert len(sel)==len(eids)
                fix=C.CENTRES[tape["win"][sel]].to(DEV)
                gp=E.fovea(model.perception,M.crop(data["frames"][rr,t],fix))
                p=M.Percept(obs.p[rr,t],gp,obs.v[rr,t],fix)
                em=model.belief.percept_embed(p,rec[rr,t])[:,None]
                q=model.belief.tokens(em,*(data[k][rr,t,None] for k in ("reward","terminated","action")))
                state_b = M.carry_rows(state,rr)
                states=[model.belief(q,state_b)[0][:,-1],model.belief(q,base)[0][:,-1],
                        model.belief(torch.cat([tokens[rr,2*(t-8):2*t],q],1),base)[0][:,-1]]
                target=meta["reward"][sel].to(DEV)
                for j,v in enumerate(states):
                    scores[sel,j]=-model.outcome.reward_logp(model.outcome.features(v,None),target).cpu().numpy()
    mask=(tape["kind"]==0).numpy()
    panel=Dg.R.P.Panel(tape["ep"].numpy())
    out={}
    for k,m in (("uniform",mask),("night",mask&meta["night"].numpy()),("negative_reward",mask&(meta["reward"]<-.025).numpy())):
        out[k]={b:panel.paired(scores[:,0],scores[:,i],m) for i,b in enumerate(modes) if i>0}
    return out


if __name__=="__main__":
    torch.set_num_threads(2)
    saved=torch.load(E.ROOT/E.CFG["start"],mmap=True,map_location="cpu",weights_only=False)
    weights=torch.load(S.Q.WEIGHTS,mmap=True,map_location="cpu",weights_only=True)
    model,cfg=S.Q.canonical(saved,weights["model"])
    model.eval()
    res=evaluate(model,cfg)
    (OUT/"history.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res,indent=2),flush=True)
