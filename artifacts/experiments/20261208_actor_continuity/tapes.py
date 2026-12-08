"""Collect frozen Saccade observations once for paired display comparisons."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from saccade import data as D, train as T

HERE = Path(__file__).resolve().parent
OUT = HERE / "run"
EXP = HERE.parent
JOINT = EXP / "20261207_ap1p4_joint_look/run"
CKPT = JOINT / "look_scheduled/ckpt_35.pt"
READER = EXP / "20261207_display_bundle/run/jointlook5000/display_ghosts.pt"
SUP = JOINT / "demo_5000"
VIEW = import_module("artifacts.experiments.20261207_demo_rollout_stability.viewer")
PLAY = VIEW.PLAY
TRACK = import_module("artifacts.experiments.20261207_ap1p4_demo.player_track")
PRESENT = import_module("artifacts.experiments.20261207_ap1p4_playability.presence")


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    reader = PLAY.load_reader(READER)
    model,cfg = PLAY.OVERLAY.PLAY.load(CKPT,device,reader.world_sha256)
    episodes = D.load_split(cfg)["dev"]
    eye = (*VIEW.qualified_eye(CKPT)[:-1],1.)
    first, prefix = PLAY.opening_episode(episodes)
    cases = [(first,prefix,1205,720)]
    for i in np.random.default_rng(81209).permutation(len(episodes)):
        ep = episodes[i]
        f = D.episode_fields(ep)
        if i == first or ep.T < 680 or f.get("stratum") != "complete":
            continue
        phase = f["game_state"].numpy()
        starts = np.flatnonzero((phase[96:238]==0)&(phase[95:237]==0))+96
        if len(starts):
            cases.append((int(i),int(starts[0]),int(i)+33807,420))
        if len(cases)==10:
            break
    print("cases",cases,flush=True)
    for k,(i,t,seed,n) in enumerate(cases):
        dest = OUT / f"tape{k}.npz"
        if dest.exists():
            continue
        args = SimpleNamespace(episode=i,prefix=t,seed=seed,published_eye=True,
                               hidden_reader=SUP/"hidden-reader.pt",phase_reader=SUP/"phase-reader.pt")
        world=VIEW.make_world("constrained",model,cfg,episodes,args,reader,eye)
        f=D.episode_fields(episodes[i])
        keys=f["actions_taken"][t-1:t-1+n].numpy()
        coarse,hidden,fixes,rewards=[],[],[],[]
        for j,key in enumerate(keys):
            obs,fix,_=world.advance(int(key))
            assert world.learned_look
            coarse.append(obs.periphery.numpy())
            hidden.append(obs.physical.numpy())
            fixes.append(fix)
            rewards.append(obs.reward)
            if obs.terminal:
                break
            if (j+1)%100==0:
                print("step",k,j+1,flush=True)
        np.savez(dest,episode=episodes[i].key,seed=seed,prefix=t,index=i,keys=keys[:len(coarse)],
                 initial=world.initial_tokens.cpu().numpy(),p=coarse,h=hidden,fixes=fixes,reward=rewards,
                 terminal=world.terminal,digest=reader.world_sha256)
        print("saved",k,len(coarse),world.terminal,flush=True)


if __name__=="__main__":
    main()
