"""Run the original-sized CPU terminal panel for a fitted outcome-aware Pac-Man head."""
import argparse
import json

import numpy as np
import torch

from .collect import RUN, EXPS, load, T, D
from .fit import reference, paired
from .guard import TERM


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("head",choices=("visual_plus_joint","append_continuation"),default="visual_plus_joint",nargs="?")
    args=a.parse_args()
    torch.set_num_threads(2)
    w,cfg,_,p=load("pacman")
    folder=RUN/"pacman"
    ck=torch.load(folder/(args.head+".pt"),map_location="cpu",weights_only=True)
    assert ck["digest"]==T.file_sha256(p)
    head=reference(ck),ck["mean"],ck["std"],ck["temperature"]
    contra=EXPS/"20261207_ap1p4_demo/run/eye3500"
    old40=json.loads((contra/"incumbent40.json").read_text())
    candidate40=json.loads((contra/"terminal-cpu.json").read_text())
    split=D.load_split(cfg)
    report={}
    for split_name,n,seed in (("monitor",32,62124),("dev",100,62125)):
        sites,_=TERM.terminal_sites(split[split_name],n,np.random.default_rng(seed))
        roots=[TERM.Root(split_name,i,t,False) for i,t in sites]
        result=[]
        for j in range(0,len(roots),4):
            batch=roots[j:j+4]
            values=TERM.take_batch(w,cfg,split,batch,head,44104+j+(32 if split_name=="dev" else 0),0,"mixture",
                                   learned_fraction=.4)
            for k,b in enumerate(batch):
                i=j+k
                ref=candidate40["parts"][split_name]["readings"]["candidate40"][i]
                baseline=old40["parts"][split_name]["reads"][i]
                game=split[split_name][b.index].key
                assert ref["game"]==baseline["game"]==game and ref["time"]==baseline["time"]==b.tick
                p0=float(np.mean([r["base_p"][k] for r in values]))
                assert abs(p0-ref["p0"])<1e-6
                delta=float(np.mean([r["delta"][k] for r in values]))
                result.append(dict(game=game,time=b.tick,delta=delta,p0=p0,old40=baseline["delta"],candidate40=ref["delta"]))
            if j%12==0:
                print(split_name,j+len(batch),len(roots),flush=True)
        rows=[(r["game"],r["time"],split_name) for r in result]
        x=np.array([r["delta"] for r in result])
        rng=np.random.default_rng(271207).integers(len(x),size=(6000,len(x)))
        labels={"games":len(x),"versus_uniform":paired(x,rows,np.ones(len(x),bool)),
                "release_lower05":float(np.quantile(x[rng].mean(1),.05))}
        for k in ("old40","candidate40"):
            labels["versus_"+k]=paired(x-np.array([r[k] for r in result]),rows,np.ones(len(x),bool))
        report[split_name]={"readings":labels,"rows":result}
        (folder/(args.head+"-release.json")).write_text(json.dumps(report,indent=2)+"\n")
        print(split_name,labels,flush=True)


if __name__=="__main__":
    main()
