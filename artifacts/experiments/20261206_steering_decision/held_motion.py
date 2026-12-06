"""Secondary first-frame steering guard on the original FINAL held-key panel."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D
from saccade.demo_display.world import load_world
from saccade.train import file_sha256

from .first_motion import HERE,PAIR,SHORT,FIRST,V2

P=FIRST.P
ROOT=HERE.parent/"20261205_pacman_canonical/run"
POS=HERE.parent/"20261204_pacman_corpus_v2/run/positions_v2.npz"
S=PAIR.SCORE


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms",nargs="+")
    parser.add_argument("--out",type=Path,default=HERE/"held_motion.json")
    a=parser.parse_args()
    torch.set_num_threads(2)
    groups={}
    for row in json.loads((ROOT/"held_panel.json").read_text()):
        groups.setdefault(row["key"],row)
    rows=list(groups.values())
    ledger={(v["key"],v["frame"]):v["values"] for v in map(json.loads,(ROOT/"captured_engine.jsonl").read_text().splitlines())}
    picks=[max(r["options"],key=lambda x:x[1])[0] for r in rows]
    anchors=np.array([ledger[r["key"],r["frame"]][p]["anchor"][:2] for r,p in zip(rows,picks)])
    targets={k:np.array([ledger[r["key"],r["frame"]][q if k=="held" else "0"]["states"][0][:2]
                         for r,q in zip(rows,picks)]) for k in ("held","release")}
    actual={k:S.delta(v,anchors) for k,v in targets.items()}
    with np.load(POS) as z:
        offsets=dict(zip(z["keys"],np.r_[0,np.cumsum(z["lengths"])]))
        previous=z["pos"][[offsets[r["key"]]+r["frame"]-2 for r in rows]]
    motion=S.delta(anchors,previous)
    reversal=(S.norm(motion)>1.5)&(S.norm(actual["held"])>1.5)&(S.aim(motion,actual["held"])<-.7)
    assert reversal.sum()>=30
    rng=np.random.default_rng(22763)
    report={"roots":len(rows),"reversals":int(reversal.sum()),"arms":{}}
    data={}
    for arm in a.arms:
        ck=V2/"world/ckpt_10.pt" if arm=="v2" else HERE.parent/f"20261206_steering_culprit/run/pilot_{arm}/pilot_{arm}.pt"
        model,cfg=load_world(ck,torch.device("cpu"))
        eps=D.load_split(cfg)["final"]
        tracker=PAIR.DIAG.Tracker().eval()
        tracker.load_state_dict(torch.load(V2/"diagnose/readers.pt",weights_only=True,map_location="cpu")["tracker"])
        out={k:[] for k in targets}
        for i in range(0,len(rows),8):
            group=rows[i:i+8]
            assert all(eps[r["index"]].key==r["key"] for r in group)
            warm=[SHORT.warm_short(model,cfg,eps,r["index"],r["frame"],48) for r in group]
            for k in out:
                actions=[int(x) for x in picks[i:i+len(group)]] if k=="held" else [0]*len(group)
                with torch.inference_mode():
                    out[k].append(np.stack([tracker.read(FIRST.coarse(model,cfg,warm,actions,s+i,False))[0].numpy()
                                            for s in (22764,22771)]))
        measures={}
        for k,pieces in out.items():
            xy=np.concatenate(pieces,1)
            diff=S.delta(xy,anchors)
            eligible=(S.norm(actual[k])>1.5)&reversal
            ok=(S.aim(diff,actual[k])>=.85)&(S.norm(diff)>=1.5)&np.isfinite(diff).all(-1)
            values=ok[:,eligible]
            measures[k]={"n":int(eligible.sum()),"counts":values.sum(1).tolist()}
            data[arm,k]=values
        report["arms"][arm]={**measures,"sha256":file_sha256(ck)}
        print(arm,measures,flush=True)
    refs=[k for k in ("v2","control") if k in a.arms]
    report["paired"]={}
    for name in a.arms:
        for base in refs:
            if base==name: continue
            for kind in targets:
                y,x=data[name,kind],data[base,kind]
                ix=rng.integers(y.shape[1],size=(5000,y.shape[1]))
                d=(y.astype(float)-x).mean(0)
                report["paired"][f"{name}_minus_{base}_{kind}"]=[float(d.mean()),*np.quantile(d[ix].mean(1),(.025,.975)).tolist()]
    a.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
