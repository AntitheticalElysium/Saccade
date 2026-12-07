"""Compare the production look-token and window heads on identical frozen V4 labels."""
import argparse
from dataclasses import fields
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import chooser as C, data as D, gaze_credit as GC, gaze_rollout as GR, model as M, predictive_eye as PE, train as TR
from . import train as arm
from .look import LookHead


def on_device(carry, device):
    return tuple(type(c)(*(getattr(c,f.name).to(device) for f in fields(c))) for c in carry)


@torch.no_grad()
def tape(model,cfg,controller,episodes,limit,source=None,seed=0):
    """Share exactly the same label rows, crops, noise and causal history between heads."""
    dev=controller.device
    settings=cfg["data"]
    prefix=settings["context_prefix"]
    lanes=settings["streams"]
    streams=D.Streams(episodes,lanes,prefix,seed or arm.FT.WORLD_SEED,D.frame_offsets(episodes))
    if source is None:
        carry=model.belief.initial(lanes,dev)
        beliefs=torch.zeros(lanes,prefix+1,cfg["belief"]["width"],device=dev)
        record=arm.FT.CE.initial(model,lanes,prefix,dev)
    else:
        streams.load_state(source["streams"])
        carry=on_device(source["carry"],dev)
        beliefs=source["cache"].to(dev)
        record={k:v.to(dev) for k,v in source["record"].items()}
    samples=[]
    chunk_count=0
    labelled=0
    while labelled<limit:
        chunk=streams.next(arm.FT.STEPS)
        seed_here=281903+seed*31+chunk_count*47
        sites=arm.JOINT.sites(chunk,model,prefix,16,np.random.default_rng(seed_here))
        credit=GC.Credit(chunk,sites,seed_here+1,dev,alternatives=49)
        data={k:torch.as_tensor(chunk[k],device=dev) for k in
              ("frames","prev_action","first","valid","reward","terminated","action")}
        prior=chunk["fixation"][:,prefix:]
        index=(prior[...,0]-1)*7+(prior[...,1]-1)
        uniform=(torch.as_tensor(index,device=dev,dtype=torch.float64)+.5)/len(C.CENTRES)
        pick,_=controller.rollout(data,prefix,carry,beliefs,record,uniform,cfg["edm"]["shortcut"]["context_signal"],
                                  seed_here+2,credit)
        np.testing.assert_array_equal(pick.cpu().numpy(),index)
        for row in np.array_split(np.arange(lanes),settings["accumulate_at_64"]):
            r=arm.FT.CE.p1_losses(model,D.select(chunk,row),M.carry_rows(carry,row),beliefs[row],None,cfg,
                                   np.zeros(len(row),bool),10**9,None,{k:v[row] for k,v in record.items()},
                                   gaze_credit=lambda x,pa,mem,fix,run,r=row:credit.stage(r,x,pa,mem,fix,run),caer=False)
            M.carry_put(carry,row,r[1]); beliefs[row]=r[2]
            for key,value in r[3].items():
                record[key][row]=value
            del r
        scored=credit.score(model,cfg)
        if scored is not None:
            x,y=(a.detach().cpu() for a in scored)
            # Credit returns site-major order by timestep and lane.
            s=sites[sorted(range(len(sites)),key=lambda i:(sites[i,1],sites[i,0]))]
            assert len(x)==len(s)
            g=chunk["episode"][s[:,0],s[:,1]]
            reward=chunk["reward"][s[:,0],s[:,1]+1]
            ended=chunk["terminated"][s[:,0],s[:,1]+1]
            samples.append((x,y,g,reward,ended)); labelled+=len(s)
        chunk_count+=1
        if chunk_count%8==0 or labelled>=limit:
            print("teacher tape",labelled,"sites on",chunk_count,"chunks",flush=True)
    return tuple((torch.cat(a) if torch.is_tensor(a[0]) else np.concatenate(a))[:limit]
                 for a in zip(*samples,strict=True))


def fit(controller, cls, rows, seed):
    dev=controller.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        controller.candidate=cls(len(controller.mean)).to(dev)
    controller.opt=torch.optim.AdamW(controller.candidate.parameters(),lr=controller.settings["lr"],weight_decay=.05)
    loss=controller.fit(rows,controller.settings["bootstrap_steps"],torch.Generator().manual_seed(seed+8),initialize=True)
    controller.candidate.eval()
    return (controller.candidate,controller.mean.clone(),controller.std.clone(),float(controller.temp)),loss


@torch.no_grad()
def predict(head, x, mixture):
    model,mean,std,temp=head
    return torch.cat([GR.probabilities(model,p.to(mean.device),mean,std,temp,mixture).cpu() for p in x.split(48)])


def episode_stats(values,games,mask):
    if not mask.any():
        return None
    return arm.Q.paired_lower(np.asarray(values),np.asarray(games),mask)


def common_report(x,y,ids,reward,terminal,heads):
    ranks={k:predict(h,x,.2) for k,h in heads.items()}
    groups={"all":np.ones(len(x),bool),"reward_changed":reward!=0,"terminal":terminal.astype(bool)}
    advantage={k:((p-1/49)[...,None]*y).sum(1) for k,p in ranks.items()}
    advantage["look_minus_window"]=advantage["look"]-advantage["window"]
    return {k:{role:{name:episode_stats(v[:,i],ids,mask) for i,name in enumerate(GC.CREDIT_TARGETS)}
               for role,mask in groups.items()} for k,v in advantage.items()}


@torch.no_grad()
def terminals(model,cfg,split,heads,device,limit):
    """Score the same bank with the real shared-coin terminal grader."""
    G=arm.GRADER.terminal
    result={}
    for name,n in (("monitor",min(32,limit)),("dev",limit)):
        rows,_=G.terminal_sites(split[name],n,np.random.default_rng(62124 if name=="monitor" else 62125))
        roots=[G.Root(name,i,t,False) for i,t in rows]
        ids=np.array([r.index for r in roots]); measured={}
        for key,head in heads.items():
            values=[]
            for j in range(0,len(roots),4):
                group=roots[j:j+4]
                with TR.autocast(device,cfg):
                    traces=G.take_batch(model,cfg,split,group,head,44104+j+(32 if name=="dev" else 0),0,"mixture",
                                        device=device,learned_fraction=.2)
                values.extend(np.mean([r["delta"] for r in traces],axis=0))
            measured[key]=np.asarray(values)
        measured["look_minus_window"]=measured["look"]-measured["window"]
        result[name]={k:episode_stats(v,ids,np.ones(len(ids),bool)) for k,v in measured.items()}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-sites",type=int,default=600)
    parser.add_argument("--eval-sites",type=int,default=192)
    parser.add_argument("--terminal-roots",type=int,default=64)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    began=perf_counter(); torch.set_num_threads(2)
    cfg=arm.recipe(5000,"look"); arm.install(cfg)
    args.out.mkdir(parents=True,exist_ok=True)
    source=torch.load(arm.FT.SOURCE,weights_only=False,mmap=True,map_location="cpu")
    dev=torch.device("cuda")
    model=M.M0(cfg).to(dev).eval().requires_grad_(False)
    model.load_state_dict(source["model"])
    model.denoiser.checkpoint=cfg["p1"]["activation_checkpointing"]
    split=D.load_split(cfg)
    ctrl=PE.Controller(model,cfg,args.out,dev,arm.FT.WORLD_SEED)
    train=tape(model,cfg,ctrl,split["train"],args.train_sites,source)
    del source
    torch.cuda.empty_cache()
    held=tape(model,cfg,ctrl,split["dev"],args.eval_sites,seed=271207)
    paired=[]; heads={}
    for seed in (73741,73742,73743):
        found={}
        for k,cls in (("look",LookHead),("window",arm.WINDOW)):
            h,loss=fit(ctrl,cls,train[:2],seed)
            found[k]=h
            print(k,seed,loss,flush=True)
        if not heads:
            heads=found
        paired.append(common_report(*held,found))
    result=dict(source=arm.START,world_weight_updates=0,train_rows=len(train[0]),train_terminal=int(train[-1].sum()),
                distinct_train_episodes=int(len(np.unique(train[2]))),eval_rows=len(held[0]),eval_terminal=int(held[-1].sum()),
                common_history=paired)
    (args.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print("common history comparison written",flush=True)
    result["acquired_terminal"]=terminals(model,cfg,split,heads,dev,args.terminal_roots)
    result["seconds"]=perf_counter()-began
    (args.out/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["acquired_terminal"],flush=True)


if __name__=="__main__":
    main()
