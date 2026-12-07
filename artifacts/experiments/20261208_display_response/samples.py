"""Match the live sampler, collect real and generated transition sequences."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import json
import argparse
import numpy as np
import torch
from saccade import data as D

T = import_module("artifacts.experiments.20261208_actor_continuity.tapes")
PROBE = import_module("artifacts.experiments.20261207_demo_lifecycle.probe")
ROOT = Path(__file__).resolve().parent
OUT = ROOT/"run"
OUT.mkdir(exist_ok=True)
def options(i,t,seed):
    return SimpleNamespace(episode=i,prefix=t,seed=seed,published_eye=True,hidden_reader=T.SUP/"hidden-reader.pt",
                           phase_reader=T.SUP/"phase-reader.pt")

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--set", choices=["pilot","train","holdout","verify","external"],default="pilot")
    args=parser.parse_args()
    torch.set_num_threads(2)
    model,cfg=T.PLAY.OVERLAY.PLAY.load(T.CKPT,torch.device("cuda"))
    eye=(*T.VIEW.qualified_eye(T.CKPT)[:-1],1.)
    reader=T.PLAY.load_reader(T.READER)
    eps=D.load_split(cfg)["train" if args.set=="train" else "dev"]
    if args.set=="external":
        eps=D.load_split({"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}})["dev"]
    folder=OUT if args.set=="pilot" else OUT/args.set
    folder.mkdir(exist_ok=True)
    target={"pilot":24,"train":64,"holdout":40,"verify":32,"external":32}[args.set]
    excluded=set()
    if args.set in ("holdout","verify"):
        excluded={i for _,i,_ in json.loads((OUT/"cases.json").read_text())}
        excluded.update(int(np.load(T.OUT/f"tape{k}.npz")["index"]) for k in range(10))
    if args.set=="verify":
        excluded.update(i for _,i,_ in json.loads((OUT/"holdout/cases.json").read_text()))
        used={D.episode_fields(eps[i])["parent_seed"] for i in excluded}
        excluded.update(i for i,e in enumerate(eps) if D.episode_fields(e)["parent_seed"] in used)
    eligible=[i for i,e in enumerate(eps) if i not in excluded and
              (args.set!="train" or D.episode_fields(e)["stratum"]=="complete")]
    roots=PROBE.cases([eps[i] for i in eligible],max(48,target*2))
    cases=[]
    for kind in ("death","early","frightened","active","ready"):
        choices=roots.get(kind,roots["death"])
        for index,t in choices:
            i=eligible[index]
            f=D.episode_fields(eps[i])
            if kind=="active":
                t-=18
            if t<40 or t+7>eps[i].T:
                continue
            if kind in ("active","frightened") and not (f["game_state"][t-1:t+6]==0).all():
                continue
            cases.append((kind,i,t))
            if sum(k==kind for k,_,_ in cases)==target: break
    (folder/"cases.json").write_text(json.dumps(cases))
    print("cases",len(cases),flush=True)
    for j,(kind,i,t) in enumerate(cases):
        path=folder/f"site{j:03d}.npz"
        if path.exists(): continue
        f=D.episode_fields(eps[i])
        world=T.VIEW.make_world("constrained",model,cfg,eps,options(i,t,950171+7*i+t),reader,eye)
        rgb=D.frames_of(eps[i],t-20,t+5)
        true_p=model.perception.periphery(torch.from_numpy(rgb).cuda())[0].float().cpu().numpy()
        zs=[];hs=[]; rewards=[]
        for key in f["actions_taken"][t-1:t+5]:
            obs,_,_=world.advance(int(key))
            zs.append(obs.periphery.numpy());hs.append(obs.physical.numpy());rewards.append(obs.reward)
            if obs.terminal: break
        np.savez(path,kind=kind,index=i,t=t,phase=f["game_state"][t-20:t+6].numpy(),factual=true_p,
                 predicted=zs,hidden=hs,rewards=rewards,ended=world.terminal)
        if j%5==0: print(j,kind,flush=True)

if __name__=="__main__":
    main()
