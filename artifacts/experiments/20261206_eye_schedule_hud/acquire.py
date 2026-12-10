"""A matched frozen-world eye adaptation test on its own acquired histories."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, gaze_rollout as G, train as T
from artifacts.pacman_display.world import load_world

from .rates import C, E, F


def sealed_sites(cfg,n):
    split=D.load_split(cfg)["final"]
    blocked_path=E.ROOT/"20261205_pacman_canonical/run/branch_input.json"
    blocked={x["key"] for x in json.loads(blocked_path.read_text())} if blocked_path.is_file() else set()
    rng=np.random.default_rng(120673)
    clips=[]
    for i in rng.permutation(len(split)):
        e=split[i]
        if e.key in blocked or e.T<110:
            continue
        roles=("ordinary","changed_reward","terminal")
        labels=D.episode_fields(e)
        r=labels["rewards"].numpy(); terminal=labels["terminated"].numpy()
        t=np.arange(E.PAST+24,e.T)
        name=roles[len(clips)%len(roles)]
        if name=="terminal":
            t=t[terminal[t]]
        if name=="changed_reward":
            t=t[r[t]!=0]
        if len(t):
            clips.append((e,int(rng.choice(t)),name))
        if len(clips)==n:
            break
    return clips


def context(model,cfg,rows,warm,seed,rng):
    s=E.prepare(model,cfg,[(ep,t-warm,k) for ep,t,k in rows],seed,extra=warm)
    i=E.PAST+warm+1
    noise=torch.randn(s["obs"].g[:,i:i+1].shape,generator=torch.Generator().manual_seed(seed+1))
    future=s["history"][0][:,i:i+1],noise,s["history"][2][:,i:i+1]
    uniforms=torch.as_tensor(rng.random((len(rows),warm+1)))
    probe=torch.as_tensor(rng.integers(49,size=len(rows)))
    return s,uniforms,probe,future


@torch.inference_mode()
def teach(model,cfg,head,rows,warm):
    rng=np.random.default_rng(120674)
    tapes={"uniform_rollin":[],"learned_rollin":[]}
    start_time=perf_counter()
    for i in range(0,len(rows),3):
        batch=rows[i:i+3]
        s,u,p,f=context(model,cfg,batch,warm,120675+i,rng)
        w=torch.from_numpy(np.stack([rng.permutation(49)[:4] for _ in batch]))
        all_windows=torch.arange(49).expand(len(batch),-1)
        for name,active in (("uniform_rollin",None),("learned_rollin",head)):
            branch,x,*_=C.acquired_anchor(model,cfg,s,active,u,warm,f)
            reward=E.reward_matrix(model,branch,all_windows)[...,0]
            visual=E.visuals(model,cfg,branch,w,p,120676+i)[...,1]
            tapes[name].append((x.half(),reward,w,visual))
        if i%12==0 or i+len(batch)==len(rows):
            print("fresh teaching",i+len(batch),"/",len(rows),"s",round(perf_counter()-start_time,1),flush=True)
    return {k:tuple(torch.cat(x) for x in zip(*z)) for k,z in tapes.items()}


def update(metadata, fresh, archive, steps, path):
    net=G.Head(len(metadata["mean"]))
    net.load_state_dict(metadata["head"])
    std=metadata["std"]; mean=metadata["mean"]; scale=metadata["scale"]
    opt=torch.optim.AdamW(net.parameters(),lr=5e-5,weight_decay=.05)
    gen=torch.Generator().manual_seed(120677)
    for _ in range(steps):
        terms=[]
        for x,r,w,g in (fresh,archive):
            ids=torch.randint(len(x),(16,),generator=gen)
            representation=(x[ids].float()-mean)/std
            score=net(representation)
            visual=score[...,1].gather(1,w[ids])
            terms.append((F.center(score[...,0])-F.center(r[ids])/scale[0]).square().mean())
            terms.append((F.center(visual)-F.center(g[ids])/scale[1]).square().mean())
        loss=torch.stack(terms).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
    torch.save({**metadata,"head":net.state_dict()},path)
    return net.eval().requires_grad_(False),mean,std,.125


def assess(model,cfg,heads,rows,warm):
    data={k:[] for k in heads}
    rng=np.random.default_rng(120678)
    started=perf_counter()
    for i in range(0,len(rows),3):
        batch=rows[i:i+3]
        s,u,p,f=context(model,cfg,batch,warm,120679+i,rng)
        for name,head in heads.items():
            score,visual,*_=C.run_policy(model,cfg,s,head,u,warm,p,f,120680+i)
            data[name].append(torch.cat((score,visual[:,1:]),dim=1))
        if i%12==0 or i+len(batch)==len(rows):
            print("fresh evaluation",i+len(batch),"/",len(rows),"s",round(perf_counter()-started,1),flush=True)
    result={k:torch.cat(v).numpy() for k,v in data.items()}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--train",type=int,default=64)
    p.add_argument("--eval",type=int,default=36)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--name",default="acquisition_adapt")
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    assert not model.record.fovea
    ck=torch.load(E.RUN/"local_refit.pt",weights_only=True,map_location="cpu")
    assert ck["world_sha256"]==T.file_sha256(a.checkpoint)
    head=E.load_head(E.RUN/"local_refit.pt")
    old=[F.load("train"),F.load("train_extra")]
    avoid={q[0] for item in old for q in item["position"]}
    roots=[(ep,t,k) for ep,t,k in E.panel(cfg,"train",512+a.train+40)
           if ep.key not in avoid and t>=E.PAST+a.warm][:a.train]
    assert len(roots)==a.train
    held=sealed_sites(cfg,a.eval)
    assert len(held)==a.eval
    assert {e.key for e,_,_ in roots}.isdisjoint(e.key for e,_,_ in held)
    archive=tuple(torch.cat(tuple(z[k] if k!="rw" else z[k][...,0] for z in old)) for k in ("x","rw","windows","visual"))
    tapes=teach(model,cfg,head,roots,a.warm)
    heads={"uniform_gaze":None,"bootstrap":head}
    for name,rows in tapes.items():
        heads[name]=update(ck,rows,archive,a.steps,E.RUN/f"{a.name}_{name}.pt")
    out=assess(model,cfg,heads,held,a.warm)
    report={"sites":len(held),"fresh_training":len(roots),"warm":a.warm,"head_update_steps":a.steps,"comparisons":{}}
    roles={"all":np.ones(len(held),bool),"ordinary":np.array([k=="ordinary" for _,_,k in held]),
           "terminal":np.array([k=="terminal" for _,_,k in held])}
    for who,ref in (("bootstrap","uniform_gaze"),("learned_rollin","uniform_gaze"),("uniform_rollin","uniform_gaze"),
                    ("learned_rollin","bootstrap"),("learned_rollin","uniform_rollin")):
        d = out[who]-out[ref]
        report["comparisons"][f"{who}_minus_{ref}"]={key:{name:F.ci(d[mask,i]) for i,name in enumerate(("reward","continuation","visual"))}
                                                   for key,mask in roles.items()}
    (E.RUN/f"{a.name}.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v["all"] for k,v in report["comparisons"].items()},indent=2),flush=True)


if __name__=="__main__":
    main()
