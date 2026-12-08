"""Paired Craftax check of the production look-token architecture and joint credit."""
from importlib import import_module
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR

COLLECT = import_module("artifacts.experiments.20261207_eye_outcome_credit.collect")
JUDGE = import_module("artifacts.experiments.20261207_eye_outcome_credit.guard")
LOOK = import_module("artifacts.experiments.20261207_ap1p4_joint_look.look").LookHead
OUT = Path(__file__).resolve().parent / "run"


def collect_visual(model,cfg,episodes,tape,train,dense=False):
    roles = np.array([r[2] for r in tape["rows"]])
    rng = np.random.default_rng(851 if train else 292)
    indices = np.concatenate([rng.permutation(np.flatnonzero(roles==kind))[:(16 if train else 6)]
                              for kind in ("terminal","near_terminal","ordinary","changed_reward")])
    lookup = {ep.key:i for i,ep in enumerate(episodes)}
    roots = [(lookup[key],t,kind) for key,t,kind in [tape["rows"][i] for i in indices]]
    pieces = []
    for i in range(0,len(roots),4):
        chunk = roots[i:i+4]
        windows = np.stack([rng.choice(49,4,replace=False) for _ in chunk]) if train and not dense else None
        x,y,v = COLLECT.snapshot(model,cfg,episodes,chunk,180923+i,visual=True,
                                 visual_windows=torch.from_numpy(windows) if windows is not None else None)
        pieces.append((x.float(),y.sum(-1),v,np.broadcast_to(np.arange(49),(len(chunk),49)) if dense and train else windows))
        if i%16==0:
            print("visual",train,i+len(chunk),len(roots),flush=True)
    x,y,v = (torch.cat([item[k] for item in pieces]) for k in range(3))
    return x,y,v,torch.from_numpy(np.concatenate([item[3] for item in pieces])) if train else None


def fit(cls,x,y,v,windows,seed):
    torch.manual_seed(seed)
    head=cls(x.shape[-1]); opt=torch.optim.AdamW(head.parameters(),lr=2.e-4)
    mu=x.mean((0,1)); std=x.std((0,1)).clamp_min(.02)
    center=lambda p:p-p.mean(1,keepdim=True)
    y=center(y); v=center(v)
    labels=(y/y.square().mean().sqrt().clamp_min(1e-5),v/v.square().mean().sqrt().clamp_min(1e-5))
    for _ in range(700):
        ix=torch.randint(len(x),(24,))
        out=head((x[ix]-mu)/std)
        r=center(out[...,0]); f=center(out[...,1].gather(1,windows[ix]))
        loss=(r-labels[0][ix]).square().mean()+(f-labels[1][ix]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return dict(head=head.eval().requires_grad_(False),mean=mu,std=std,temperature=.125)


@torch.no_grad()
def main():
    # Enable gradients only while fitting the two heads.
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2); OUT.mkdir(parents=True,exist_ok=True)
    m,cfg,prior,path=COLLECT.load("craftax")
    eps=D.load_split(cfg)
    directory=COLLECT.RUN/"craftax"
    train,test=[torch.load(directory/f"{name}.pt",weights_only=True,map_location="cpu") for name in ("train","dev")]
    tr=collect_visual(m,cfg,eps["train"],train,True,args.dense)
    ev=collect_visual(m,cfg,eps["dev"],test,False)
    with torch.enable_grad():
        heads={k:fit(cls,*tr,35161) for k,cls in (("window",GR.Head),("look",LOOK))}
    def distribution(state,x,share):
        return GR.probabilities(state["head"],x,state["mean"],state["std"],state["temperature"],share)
    report=dict(source=str(path),fit_sites=len(tr[0]),visual_test_sites=len(ev[0]),visual_labels_per_training_site=49 if args.dense else 4,
                common_history={})
    output=OUT/("eye_dense.json" if args.dense else "eye.json")
    mask=JUDGE.groups(test["rows"]) if hasattr(JUDGE,"groups") else {
        name:np.array([row[2]==name for row in test["rows"]])
        for name in ("terminal","changed_reward","ordinary","near_terminal")}
    for share in (.2,.8):
        a,b=[distribution(model,test["x"].float(),share) for model in heads.values()]
        label=test["y"]
        net=distribution(heads["look"],ev[0],share)
        w=distribution(heads["window"],ev[0],share)
        report["common_history"][share]=dict(
            visual_look_minus_window=float(((net-w)*ev[2]).sum(-1).mean()),
            visual_look_minus_uniform=float(((net-1/49)*ev[2]).sum(-1).mean()),
            outcome_look_minus_window={k:JUDGE.paired(((b-a)*label.sum(-1)).sum(-1),test["rows"],ok) for k,ok in mask.items()})
    output.write_text(json.dumps(report,indent=2))
    states={k:dict(v) for k,v in heads.items()}
    states["reference"]={**prior,"head":JUDGE.reference(prior)}
    with patch.object(JUDGE,"reference",lambda state:state["head"]):
        report["acquired_at_40_percent"]=JUDGE.acquired(m,cfg,eps["dev"],test["rows"],states,full=True)
    output.write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__ == "__main__":
    main()
