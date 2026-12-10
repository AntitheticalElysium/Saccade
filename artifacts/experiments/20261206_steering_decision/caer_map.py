"""Test whether an action-null map already finds the known counterfactual footprint."""
import argparse
import json
import zlib
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, model as M
from artifacts.pacman_display.world import load_world

from .first_motion import HERE,PAIR,SHORT,FIRST,V2

P=FIRST.P

def frame(branch):
    with (PAIR.P/branch["path"]).open("rb") as f:
        z=zlib.decompress(f.read(branch["sizes"][0]))
    return np.pad(np.frombuffer(z,np.uint8).reshape(288,224,3),((0,0),(32,32),(0,0)))


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocabulary",action="store_true")
    a=ap.parse_args()
    torch.set_num_threads(2)
    panel=json.loads(PAIR.PANEL.read_text())
    model,cfg=load_world(V2/"world/ckpt_10.pt",torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    den=model.denoiser
    report={key:[] for key in ("uniform","null_tau0","swap_tau0","null_tau4","swap_tau4","change")}
    if a.vocabulary:
        report.update(random_actual_tau0=[],random_actual_tau4=[])
    start=perf_counter()
    for j in range(0,96,8):
        rows=panel["trials"][j:j+8]
        args=[(r["source_index"],r["frame"]) for r in rows]
        warm=[SHORT.warm_short(model,cfg,eps,i,t,48) for i,t in args]
        past,_,belief,raw,_,dims=P.stack_snaps(warm)
        before=torch.from_numpy(np.stack([D.frames_of(eps[i],t-1,t-1)[0] for i,t in args]))
        physical=model.perception.periphery(before)[0]
        views={k:model.perception.periphery(torch.from_numpy(np.stack([frame(r["branches"][k]) for r in rows])))
                for k in ("turn","straight")}
        pm=(views["turn"][0]-views["straight"][0]).norm(dim=-1)
        true=pm>=pm.max(dim=-1,keepdim=True).values*.25
        contains={}
        def mass(score):
            return (score*true).sum(-1)/score.sum(-1).clamp_min(1e-8)
        def pack(score):
            return torch.stack((mass(score),true.gather(1,score.argmax(1,keepdims=True))[:,0].float()),1)
        report["uniform"].append(torch.stack((true.float().mean(1),true.float().mean(1)),1))
        fix=torch.ones(len(rows),1,2,dtype=torch.long)
        head_zero=torch.full((len(rows),1),-1,dtype=torch.long)
        actions={k:torch.tensor([r["branches"][k]["keys"][0] for r in rows])[:,None] for k in views}
        for which,(p,v) in views.items():
            mem=model.belief.memory(belief),raw[:,None]
            generator=torch.Generator().manual_seed(22758+j)
            rand=lambda a:torch.randn(a.shape,generator=generator)
            ep,ev=rand(p),rand(v)
            g=torch.zeros((len(rows),1,*dims[1]))
            other="turn" if which=="straight" else "straight"
            for k in (0,4):
                tau=k/den.k_max
                noise=(tau*p+(1-tau)*ep,tau*v+(1-tau)*ev)
                obs=(noise[0][:,None],g,noise[1][:,None])
                code=torch.full_like(head_zero,M.shortcut_code(k,den.k_max.bit_length()-1,den.k_max))
                def y(action):
                    return den.step(obs,code,action,mem,fix,past)[0][0][:,0]
                active=y(actions[which])
                null=(active-y(head_zero)).norm(dim=-1)
                swap=(active-y(actions[other])).norm(dim=-1)
                for name,value in (("null",null),("swap",swap)):
                    contains.setdefault(f"{name}_tau{k}",[]).append(pack(value))
                if a.vocabulary:
                    maps=[]
                    for key in range(cfg["data"]["actions"]):
                        score=pack((active-y(torch.full_like(head_zero,key))).norm(dim=-1))
                        maps.append(score*(actions[which]!=key))
                    average=torch.stack(maps).sum(0)/(len(maps)-1)
                    contains.setdefault(f"random_actual_tau{k}",[]).append(average)
            contains.setdefault("change",[]).append(pack((p-physical).norm(dim=-1)))
        for k,v in contains.items(): report[k].append(torch.stack(v).mean(0))
        if j%32==0: print("matched effect maps",j+len(rows),"elapsed",round(perf_counter()-start),flush=True)
    out={}
    for k,data in report.items():
        x=torch.cat(data).numpy()
        out[k]={"fraction_effect_mass_on_affected":PAIR.interval(x[:,0]),
                "highest_scored_cell_is_affected":PAIR.interval(x[:,1])}
    target="caer_effect_map_vocabulary.json" if a.vocabulary else "caer_effect_map.json"
    (HERE/target).write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2),flush=True)


if __name__=="__main__":
    main()
