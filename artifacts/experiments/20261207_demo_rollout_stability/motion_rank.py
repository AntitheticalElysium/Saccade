"""Fit a next-direction score from recorded transitions for choosing native proposals."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import cross_entropy

from saccade import data as D

DEMO = importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.sampling_stability")
ROOT = Path(__file__).resolve().parent
RUN = ROOT/"run"
V2 = {"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}


def motion(delta):
    dx,dy = delta.unbind(-1)
    horizontal = torch.where(dx<0,2,4)
    vertical = torch.where(dy<0,1,3)
    return torch.where(delta.square().sum(-1)<2.25,0,torch.where(dx.abs()>=dy.abs(),horizontal,vertical))


class MotionRank(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Embedding(36*32,32)
        self.head = nn.Sequential(nn.Linear(44,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,5))

    def forward(self, pos, heading, action):
        tile = (pos/8.).floor().long()
        here = self.cell(tile[...,1].clamp(0,35)*32 + tile[...,0].clamp(0,31))
        fraction = (pos/8.)%1
        cond = torch.cat((fraction,nn.functional.one_hot(heading,5),nn.functional.one_hot(action,5)),-1)
        return self.head(torch.cat((here,cond),-1))


def data(episodes, archive):
    q = np.load(archive)
    pos=q["pos"]; offsets=q["offsets"]
    tapes=[]
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
        f=D.episode_fields(episodes[i])
        assert episodes[i].T+1==b-a
        ph = f["game_state"].numpy()
        key = f["actions_taken"].numpy()[1:b-a-1]
        pts = pos[a:b]
        prev,at,nxt = pts[:-2],pts[1:-1],pts[2:]
        da, db = at-prev,nxt-at
        valid = (np.isfinite(da).all(1)&np.isfinite(db).all(1)&(np.linalg.norm(da,axis=1)<=10)&
                 (np.linalg.norm(db,axis=1)<=10)&(ph[:-2]==0)&(ph[1:-1]==0)&(ph[2:]==0))
        tapes.append((at[valid],da[valid],key[valid],db[valid]))
    pos, before, cmd, next_ = [torch.as_tensor(np.concatenate(x)) for x in zip(*tapes,strict=True)]
    return pos, motion(before), cmd.long(), motion(next_)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--steps",type=int,default=1800)
    args=a.parse_args()
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(662)
    d=D.load_split(V2)
    tr, dv = [data(d[k],DEMO.FULL_READER.with_name(f"tokens_{k}.npz")) for k in ("train","dev")]
    net=MotionRank()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for _ in range(args.steps):
        idx=torch.randint(len(tr[0]),(384,))
        pos,head,act,goal=(z[idx] for z in tr)
        loss=cross_entropy(net(pos,head,act),goal)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pos,head,act,goal=dv
        logs=net(pos,head,act)
        pred=logs.argmax(-1)
        d=act!=0
        turn=d&(head!=act)&(head!=0)&(goal==act)
        record=dict(train=len(tr[0]),dev=len(dv[0]),accurate=float((pred==goal).float().mean()),
                    nll=float(cross_entropy(logs,goal)), turn_n=int(turn.sum()),
                    turn_right=float((pred[turn]==goal[turn]).float().mean()),
                    keep_heading=float((head==goal).float().mean()))
    torch.save(net.state_dict(),RUN/"motion.pt")
    (RUN/"motion.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    main()
