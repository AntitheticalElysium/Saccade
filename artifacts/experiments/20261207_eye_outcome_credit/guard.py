"""Check whether the altered eye preserves visual prediction and works on acquired histories."""
import argparse
import importlib
import json
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D

from .collect import RUN, load, snapshot
from .fit import reference, chances, paired

TERM=importlib.import_module("artifacts.experiments.20261207_eye_terminal_audit.terminal")


def read_heads(path):
    return {k:torch.load(path/(f"{k}.pt"),map_location="cpu",weights_only=True)
            for k in ("reference","reward_only","visual_plus_joint","append_continuation")}


@torch.inference_mode()
def visual(domain, model, cfg, eps, metadata, states):
    keys={e.key:i for i,e in enumerate(eps)}
    rows=[(keys[k],t,c) for k,t,c in metadata if c=="ordinary"][:24]
    blocks=[snapshot(model,cfg,eps,rows[i:i+4],97215+i,visual=True) for i in range(0,len(rows),4)]
    x, _, label=(torch.cat(a) for a in zip(*blocks))
    result={}
    source=metadata_for(keys,rows)
    for q in (.4,.8):
        values={}
        for k,s in states.items():
            z=(x.float()-s["mean"])/s["std"]
            p=chances(reference(s)(z).sum(-1),s["temperature"],q)
            values[k]=(p*label).sum(-1)
        values["uniform"]=label.mean(-1)
        result[str(q)]={name:dict(against_reference=paired(value-values["reference"],source,np.ones(len(x),bool)),
                                  against_uniform=paired(value-values["uniform"],source,np.ones(len(x),bool)))
                        for name,value in values.items()}
    return result


def metadata_for(keys,rows):
    inverse={v:k for k,v in keys.items()}
    return [(inverse[i],t,c) for i,t,c in rows]


@torch.inference_mode()
def acquired(model,cfg,eps,metadata,states,full=False):
    cfg={**cfg,"record":{**cfg["record"],"denoiser_noise":cfg["record"].get("denoiser_noise",0.)}}
    TERM.WARM,TERM.ACQUIRE=48,16
    keys={e.key:i for i,e in enumerate(eps)}
    heads={k:(reference(v),v["mean"],v["std"],v["temperature"]) for k,v in states.items() if k!="reward_only"}
    out={}
    cohorts = [("terminal",0),("near_terminal",-1)]
    if full:
        cohorts += [("changed_reward",-1),("ordinary",-1)]
    for kind,shift in cohorts:
        rows=[(keys[k],t,c) for k,t,c in metadata if c==kind and t>=64][:20]
        roots=[TERM.Root("dev",i,t-shift,False) for i,t,_ in rows]
        paired_scores={k:[] for k in heads}
        rewards={k:[] for k in heads}
        fixed=metadata_for(keys,rows)
        for i in range(0,len(roots),4):
            r=torch.as_tensor([float(D.episode_fields(eps[j])["rewards"][t-1]) for j,t,_ in rows[i:i+4]])
            for name, head in heads.items():
                calls=[]
                features=model.outcome.features

                def tally(*args, **kwargs):
                    features_=features(*args, **kwargs)
                    calls.append(model.outcome.reward_logp(features_,r).float().cpu().numpy())
                    return features_

                with patch.object(model.outcome,"features",tally):
                    s=TERM.take_batch(model,cfg,{"dev":eps},roots[i:i+4],head,74521+i,shift,"mixture",
                                      learned_fraction=.4)
                paired_scores[name].extend(np.array([x["delta"] for x in s]).mean(0))
                delta=np.asarray(calls).reshape(TERM.REPEATS,2,-1)
                rewards[name].extend((delta[:,1]-delta[:,0]).mean(0))
            print(kind,i+len(roots[i:i+4]),len(roots),flush=True)
        out[kind]={k:dict(against_reference=paired(np.array(v)-paired_scores["reference"],fixed,np.ones(len(rows),bool)),
                          against_uniform=paired(np.array(v),fixed,np.ones(len(rows),bool)),
                          reward_against_reference=paired(np.array(rewards[k])-rewards["reference"],fixed,np.ones(len(rows),bool)),
                          reward_against_uniform=paired(np.array(rewards[k]),fixed,np.ones(len(rows),bool)))
                   for k,v in paired_scores.items()}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain",choices=("pacman","craftax"))
    p.add_argument("mode",choices=("visual","acquired"))
    p.add_argument("--full",action="store_true",help="Include changed and ordinary reward checks in the acquired histories")
    a=p.parse_args()
    torch.set_num_threads(2)
    model,cfg,_,path=load(a.domain)
    eps=D.load_split(cfg)["dev"]
    folder=RUN/a.domain
    states=read_heads(folder)
    dev=torch.load(folder/"dev.pt",map_location="cpu",weights_only=True)
    assert {v["digest"] for v in states.values()}=={dev["digest"]}
    if a.mode=="visual":
        s=visual(a.domain,model,cfg,eps,dev["rows"],states)
    else:
        s=acquired(model,cfg,eps,dev["rows"],states,a.full)
    (folder/(a.mode+".json")).write_text(json.dumps(s,indent=2)+"\n")
    print(s,flush=True)


if __name__=="__main__":
    main()
