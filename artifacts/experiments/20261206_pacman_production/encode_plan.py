"""Create sparse factual render plans and alternate suffixes for accepted episodes."""
from collections import Counter,defaultdict
import argparse
import json

import numpy as np

from .common import Catalog,RUN,COUNT_KEYS,SUSTAINED,records


def render_task(key,job,trace,indices):
    """Replay a single path through the last requested observation."""
    x=np.asarray(trace,dtype=np.int32)
    lo,hi=int(indices[0]),int(indices[-1]+1)
    return dict(key=key,job=job,before=x[1:lo+1,0].tolist(),actions=x[lo+1:hi,0].tolist(),
                score=x[lo:hi,1].tolist(),lives=x[lo:hi,2].tolist(),level=x[lo:hi,3].tolist(),phase=x[lo:hi,4].tolist(),
                pose=x[lo:hi,5:8].tolist(),
                first=lo,requested=[int(t-lo) for t in indices])


def natural_events(parent,lo,hi):
    return {k:[i-lo for i in seq if lo+SUSTAINED.get(k,1)<=i<hi]
            for k,seq in parent["events"].items() if k in COUNT_KEYS}


def prepare(catalog,selection,episodes_path,render_path,split):
    needed=defaultdict(set)
    alternates=[]
    saved=0
    with episodes_path.open("w") as dst:
        for i,packet in enumerate(records(selection)):
            proof=Counter()
            n=0
            for j,source in enumerate(packet["refs"]):
                p=source["source"]
                parent=catalog.get(p)
                trace=np.asarray(parent["stream"],dtype=np.int32)
                lo,hi=source["begin"],source["end"]
                if "alternate" in source:
                    t=int(source["anchor"])
                    alternative=np.asarray(source["alternate"],dtype=np.int32)
                    alt_key="alt-"+source["identity"]
                    continued=np.vstack((trace[:t],alternative))
                    # Re-render the causal anchor as a byte identity witness.
                    alternate_indices=list(range(t-1,t+len(alternative)))
                    alternates.append(render_task(alt_key,catalog.jobs[p]["job"],continued,alternate_indices))
                    needed[p].update(range(lo,t))
                    views=[dict(asset=p,begin=lo,end=t),dict(asset=alt_key,begin=t,end=t+len(alternative))]
                    seq=continued[lo:]
                    ann=natural_events(parent,lo,t)
                    for key,seq0 in source["alternate_events"].items():
                        if key in COUNT_KEYS:
                            ann.setdefault(key,[]).extend(int(z+t-lo-1) for z in seq0)
                    witness={"same_factual_asset":p,"anchor_frame":t-1,"alternate_asset":alt_key,"fork":source["identity"]}
                else:
                    needed[p].update(range(lo,hi))
                    views=[dict(asset=p,begin=lo,end=hi)]
                    seq=trace[lo:hi]
                    ann=natural_events(parent,lo,hi)
                    witness=None
                assert len(seq)>=2
                proof.update({k:len(v) for k,v in ann.items()})
                n+=len(seq)
                key=f"pc4-{split}-{i:06d}-{j}"
                row=dict(key=key,split=split,job=catalog.jobs[p]["job"],parent=p,seed=parent["seed"],
                    control=bool(source.get("control",False)),stratum=packet["kind"],profile=parent["profile"],
                    actions=seq[1:,0].tolist(),score=seq[:,1].tolist(),lives=seq[:,2].tolist(),level=seq[:,3].tolist(),
                    phase=seq[:,4].tolist(),views=views,events=ann,**({"root":packet["root"]} if packet.get("root") else {}),
                    **({"witness":witness} if witness else {}))
                dst.write(json.dumps(row,separators=(",",":"))+"\n")
                saved+=1
            assert n==packet["observations"],(n,packet)
            assert all(proof[k]==v for k,v in packet["events"].items()),(i,proof,packet["events"])
    with render_path.open("w") as dst:
        for k in sorted(needed):
            row=catalog.get(k)
            task=render_task(k,catalog.jobs[k]["job"],row["stream"],sorted(needed[k]))
            dst.write(json.dumps(task,separators=(",",":"))+"\n")
        for task in alternates:
            dst.write(json.dumps(task,separators=(",",":"))+"\n")
    print(saved,"episodes",sum(map(len,needed.values())),"unique factual renders",
          sum(len(p["requested"]) for p in alternates),"alternate renders",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("waves",nargs="+");ap.add_argument("--selection",required=True)
    ap.add_argument("--name",default="train")
    ap.add_argument("--split",choices=("train","monitor","dev","final"),default="train")
    a=ap.parse_args()
    c=Catalog(a.waves)
    prepare(c,RUN/(a.selection+".jsonl"),RUN/(a.name+"_episodes.jsonl"),RUN/(a.name+"_render.jsonl"),a.split)
