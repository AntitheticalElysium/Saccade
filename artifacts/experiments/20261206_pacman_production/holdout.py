"""Prepare independent complete evaluation games and a sealed engine-matched panel."""
import argparse
import json

from .common import Catalog,RUN,COUNT_KEYS,aggregate
from .select import forks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("monitor","dev","final"))
    a=p.parse_args()
    c=Catalog([a.split])
    nat=[]
    for key in sorted(c.source):
        row=c.get(key)
        nat.append(dict(kind="complete" if row["ended"] else "truncated",profile=row["profile"],
                       observations=len(row["stream"]),events=aggregate(row),
                       refs=[dict(source=key,begin=0,end=len(row["stream"]))]))
    matched=[]
    if a.split!="monitor":
        pool=forks(c,sorted(RUN.glob(f"{a.split}_verified_[0-9].jsonl")))
        preferred=set()
        for r in sorted(pool,key=lambda r:(not r.root["strict"],tuple(r.root["geometry"]),r.root["seed"])):
            g=r.root["seed"]
            if g in preferred:continue
            matched.append(dict(kind="fork",profile=r.profile,observations=r.observations,
                                events={k:int(v) for k,v in zip(COUNT_KEYS,r.v)},
                                refs=r.refs,root=r.root))
            preferred.add(g)
        assert len(matched)>=48,(a.split,len(matched))
    out=RUN/f"{a.split}_selected.jsonl"
    out.write_text("".join(json.dumps(v,separators=(",",":"))+"\n" for v in [*nat,*matched]))
    print(a.split,len(nat),"complete trajectories",len(matched),"independent exact roots",flush=True)


if __name__=="__main__":
    main()
