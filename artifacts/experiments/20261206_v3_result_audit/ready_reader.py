"""Test the legacy READY! pixel detector on factual appearance and belief."""
import importlib
import json
from time import perf_counter

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.world import load_world

from .pairing import A,V2,V3
from .short_prefix import warm_short


def main():
    torch.set_num_threads(1)
    P=importlib.import_module("artifacts.experiments.20261206_saccade_cpu_cost.panels")
    P.DIAG.DEV=torch.device("cpu")
    rolls=np.load(P.ARCHIVE/"rollouts.npz")
    report={}
    for name, src in (("v3",V3),("v2",V2)):
        t0=perf_counter()
        model,cfg=load_world(src/"world/ckpt_10.pt",torch.device("cpu"))
        eps=D.load_split(cfg)["dev"]
        roles={"ready":[], "control":[]}
        # The target panel remains the existing archive; sampled roots need no model to select them.
        for i,s in rolls["starts_deaths"][::2]:
            ep=eps[i]
            state=D.episode_fields(ep)["game_state"].numpy()
            ts=np.flatnonzero(state[s:s+67]==1)
            if len(ts):
                roles["ready"].append((int(i),int(s+ts[len(ts)//2])))
        for i,s in rolls["starts_control"][::7]:
            assert D.episode_fields(eps[i])["game_state"][s]==0
            roles["control"].append((int(i),int(s)))
        q={}
        for role,sites in roles.items():
            ans=[]
            for i,t in sites:
                warm=warm_short(model,cfg,eps,i,t,48)
                frames=torch.from_numpy(D.frames_of(eps[i],t,t))
                with torch.inference_mode():
                    p,v=model.perception.periphery(frames)
                    ans.append(bool(P.DIAG.ready_cells(model,warm[2][:,0],p,v)[0]))
            q[role]={"n":len(sites),"shown":sum(ans)}
        report[name]=q
        print(name,q,"s",round(perf_counter()-t0),flush=True)
    (A/"ready_reader.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
