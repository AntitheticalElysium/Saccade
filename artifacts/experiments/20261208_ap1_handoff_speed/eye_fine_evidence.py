"""Remove current within-cell fine detail at the specific high-impact fixations."""
import json
import argparse
from importlib import import_module
from types import MethodType
import numpy as np
import torch

from . import evaluate as V
from .fork import E, OUT
from saccade import chooser as C, data as D, model as M, train as T

blur=import_module("artifacts.experiments.20261202_eye_finetune.eye").blurred_crop
cpu_mamba=import_module("artifacts.experiments.20261119_increment_localization.localize").mamba3_cpu


@torch.no_grad()
def main(group, draw):
    torch.set_num_threads(2)
    dev=torch.device("cpu")
    cfg,model=E.load_world(dev)
    for layer in model.belief.mixers:
        layer.forward=MethodType(cpu_mamba,layer)
    eps=D.load_split(cfg)["dev"]
    sites=V.banks(eps)
    column = 1 if group == "natural" else 2
    with np.load(OUT/f"eye_interventions_{group}_{draw}.npz") as src:
        z=dict(src)
    names=z["names"].tolist()
    before=z["uniform"][:,:32]
    after=z["learned"][:,:32]
    valid=(z["reward"]!=0)&~z["end"]
    use=valid&(abs(after-before)>1.)
    picks=z["picks"][:,[names.index("uniform"),names.index("learned")]]
    rows=[]
    for t in range(32):
        for ids in np.array_split(np.flatnonzero(use[:,t]),max(1,int(np.ceil(use[:,t].sum()/8)))):
            if not len(ids):
                continue
            count=len(ids)
            records=[]
            for j,i in enumerate(ids):
                ep,end=sites[i,[0,column]]
                rng=np.random.default_rng(892005+column*10000+16*(i//16)+700000*draw)
                warm=D.fixation_prior(rng,(16,65))[i%16]
                records.append([(int(ep),j+1,int(end)-64+k,*xy) for k,xy in enumerate(warm[:33+t])])
            d=T.tensors(D.gather(eps,records),dev)
            d["first"][:,0]=True
            raw=d["frames"]
            p,v=model.perception.periphery(raw)
            _,rs=model.record.scan(model.record.input(p),d["first"],model.record.zero(count,dev))
            xy0=d["fixation"][:,:32]
            shared={"reward":d["reward"],"terminated":d["terminated"],"action":d["action"]}
            correct=[]
            for mode in range(2):
                # The two histories have distinct crops; current interventions do not alter them.
                xy=torch.cat((xy0,C.CENTRES[torch.from_numpy(picks[ids,mode,:t])]),1)
                g=model.perception.sharp(M.crop(raw[:,:-1],xy).flatten(0,1)).unflatten(0,(count,xy.shape[1]))
                emb=model.belief.percept_embed(M.Percept(p[:,:-1],g,v[:,:-1],xy),rs[:,:-1])
                tok=model.belief.tokens(emb,*(a[:,:-1] for a in shared.values()))
                _,carry=model.belief(tok,model.belief.initial(count,dev))
                scores=[]
                for crop_mode in range(2):
                    pos=C.CENTRES[torch.from_numpy(picks[ids,crop_mode,t])][:,None]
                    crop=M.crop(raw[:,-1:],pos).flatten(0,1)
                    for pixels in (crop,blur(crop,cfg["perception"]["periphery"]["acuity"])):
                        sharp=model.perception.sharp(pixels)[:,None]
                        emb=model.belief.percept_embed(M.Percept(p[:,-1:],sharp,v[:,-1:],pos),rs[:,-1:])
                        tok=model.belief.tokens(emb,*(a[:,-1:] for a in shared.values()))
                        b,_=model.belief(tok,carry)
                        h=model.outcome.features(b[:,1],None)
                        scores.append(model.outcome.reward_logp(h,torch.from_numpy(z["reward"][ids,t])).numpy())
                correct.append(np.stack(scores,axis=1))
            vals=np.stack(correct,axis=1)
            for i,val in zip(ids,vals):
                rows.append(dict(site=int(i),step=int(t),gpu=float(after[i,t]-before[i,t]),scores=val.tolist()))
    (OUT/f"eye_fine_evidence_{group}_{draw}.json").write_text(json.dumps(rows,indent=2)+"\n")
    vals=np.asarray([x["scores"] for x in rows])
    delta=vals[:,1,2]-vals[:,0,0]
    gpu=np.asarray([x["gpu"] for x in rows])
    print("n",len(rows),"corr",np.corrcoef(gpu,delta)[0,1],"mae",abs(delta-gpu).mean(), "sign",np.mean(np.sign(delta)==np.sign(gpu)),flush=True)
    for sign in (-1,1):
        ix=sign*gpu>0
        for desc,col0,col1 in (("sharp",0,2),("blur",1,3)):
            effect=(vals[:,:,col1]-vals[:,:,col0]).mean(1)
            print(sign,desc,effect[ix].mean(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=("natural","ending"))
    parser.add_argument("draw",type=int)
    main(**vars(parser.parse_args()))
