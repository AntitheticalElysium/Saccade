"""Measure a fixation-switch cost on common factual histories and held-out credit."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_rollout as GR

from .audit import RUN

EXPS=Path(__file__).resolve().parent.parent
OUTCOME=EXPS/"20261207_eye_outcome_credit/run"
SCENE=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.eye_scene")
ENGINE=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.sampling_stability")


class Deliberate:
    """Choose a new crop only when its learned score justifies a move."""

    def __init__(self,ratio=1.6):
        self.ratio=ratio
        self.last=None

    def choose(self, p):
        best=int(np.argmax(p))
        if self.last is None or p[best]>self.ratio*p[self.last]:
            self.last=best
        return self.last


def probs(net,saved,x):
    return GR.probabilities(net,x,saved["mean"],saved["std"],saved["temperature"],1.)


@torch.inference_mode()
def features():
    checkpoint=EXPS/"20261207_ap1p4_finetune/run/regraded/ckpt_32.pt"
    world,cfg=ENGINE.AUDIT.V4.load(checkpoint,torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    rng=np.random.default_rng(902374)
    chosen=[]; at=[]
    for i in rng.permutation(len(eps)):
        e=eps[i]; ph=np.asarray(D.episode_fields(e)["game_state"])
        good=np.flatnonzero(np.convolve((ph==0).astype(int),np.ones(24,dtype=int),"valid")==24)
        good=good[(good>=48)&(good+24<=e.T)]
        if len(good):
            chosen.append(e); at.append(int(rng.choice(good)))
        if len(chosen)==20:
            break
    array, visibility=[],[]
    for j in range(0,len(chosen),2):
        x,images=SCENE.visual_features(world,cfg,chosen[j:j+2],at[j:j+2],24,11810+j)
        array.append(x.half())
        visibility.extend(SCENE.masks(row) for row in images)
    return torch.cat(array),visibility


def choose(p,mode,seed):
    g=np.random.default_rng(seed)
    if mode=="uniform":
        return g.integers(49,size=len(p))
    if mode=="published20":
        return np.asarray([g.choice(len(row),p=.2*row+.8/len(row)) for row in p])
    if mode=="sample80":
        return np.asarray([g.choice(len(row),p=.8*row+.2/len(row)) for row in p])
    policy=Deliberate(1. if mode=="greedy" else 1.6)
    return np.asarray([policy.choose(row) for row in p])


def sequence_stats(p,mask,kind):
    sel=[choose(row,kind,11984+i) for i,row in enumerate(p)]
    centers=C.CENTRES.numpy()[np.stack(sel)]
    jumping=np.linalg.norm(np.diff(centers,axis=1),axis=-1)
    ratio=np.asarray([row[np.arange(len(s)),s]/row.max(1) for row,s in zip(p,sel,strict=True)])
    totals={}
    for actor in mask[0]:
        n,right=0,0
        for index,roles in zip(sel,mask,strict=True):
            m,valid=roles[actor]; n+=int(valid.sum())
            right+=int((m[np.arange(len(index)),index]&valid).sum())
        totals[actor]=[right,n]
    return dict(changes=float((jumping>0).mean()),jump_cells=float(jumping.mean()),fraction_of_max_probability=float(ratio.mean()),coverage=totals)


@torch.inference_mode()
def holdout(domain):
    def open_(name):
        return torch.load(OUTCOME/domain/(name+".pt"),map_location="cpu",weights_only=True)
    d=open_("dev"); ref=open_("reference"); new=open_("visual_plus_joint")
    q=[]
    for saved in (ref,new):
        net=GR.Head(len(saved["mean"])).eval(); net.load_state_dict(saved["head"])
        q.append(probs(net,saved,d["x"].float()))
    ab={"uniform":torch.full_like(q[0],1/49),"reference40":.4*q[0]+.6/49,"joint40":.4*q[1]+.6/49,
        "joint_greedy":torch.nn.functional.one_hot(q[1].argmax(-1),49).float()}
    result={}
    for name,value in ab.items():
        delta=((value-ab["uniform"])[...,None]*d["y"]).sum(1)
        result[name]={}
        for role in ("ordinary","changed_reward","terminal","near_terminal"):
            mask=torch.tensor([r[2]==role for r in d["rows"]])
            result[name][role]=dict(n=int(mask.sum()),mean=delta[mask].mean(0).tolist())
    return result


def main():
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    x,valid=features()
    result={}
    for name,role in (("published","reference"),("joint","visual_plus_joint")):
        saved=torch.load(OUTCOME/"pacman"/(role+".pt"),map_location="cpu",weights_only=True)
        net=GR.Head(len(saved["mean"])).eval(); net.load_state_dict(saved["head"])
        with torch.no_grad():
            p=probs(net,saved,x.flatten(0,1)).view(*x.shape[:2],-1).numpy().astype(np.float64)
        p=p/p.sum(-1,keepdims=True)
        result[name]={kind:sequence_stats(p,valid,kind) for kind in ("uniform","published20","sample80","greedy","deliberate")}
    result["credit"]={domain:holdout(domain) for domain in ("pacman","craftax")}
    (RUN/"gaze-policy.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    main()
