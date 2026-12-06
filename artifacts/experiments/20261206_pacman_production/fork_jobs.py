"""Propose same-history alternatives from the real predecision opportunity set."""
import argparse
import json

import numpy as np

from .common import Catalog,RUN,TURN,role


def build(catalog,attempts,split,cap_games):
    n=0
    for key in sorted(catalog.source):
        row=catalog.get(key)
        if split=="train" and role(row)!="fork": continue
        if cap_games and n>=cap_games: break
        n+=1
        stream=np.asarray(row["stream"],dtype=np.int32)
        positions=np.asarray(row["events"].get(TURN,[]),dtype=np.int32)
        positions=positions[(positions>=56)&(positions+16<len(stream))]
        visited=set()
        chosen=[]
        rng=np.random.default_rng([row["seed"],312])
        for t in rng.permutation(positions):
            old,new=map(int,stream[t-1:t+1,5])
            cell=(int(stream[t-1,6]//8),int(stream[t-1,7]//8),old,new)
            if cell in visited or any(abs(t-u)<7 for u in chosen): continue
            assert stream[t,0]==new and (new-old)%2==1
            visited.add(cell); chosen.append(int(t))
            if len(chosen)>=attempts: break
        for t in sorted(chosen):
            old,new=map(int,stream[t-1:t+1,5])
            witness=int(rng.choice((12,16,16,20,24,32,40))) if split=="train" else 48
            h=int(rng.choice((6,8,8,12,16)))
            geo=stream[t-1,6:8]//8
            yield dict(key=f"{key}-p{t}",parent=key,seed=row["seed"],t=t,warm=witness,split=split,
                geometry=[int(geo[0]),int(geo[1]),old,new],profile=row["profile"],job=catalog.jobs[key]["job"],
                before=stream[1:t,0].tolist(),anchor=stream[t-1,1:].tolist(),target=stream[t,1:].tolist(),
                old=old,new=new,run=stream[t:t+h,0].tolist(),factual=stream[t:t+h].tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("waves",nargs="+")
    p.add_argument("--name",default="fork_candidates")
    p.add_argument("--attempts",type=int,default=22)
    p.add_argument("--split",choices=("train","dev","final"),default="train")
    p.add_argument("--cap-games",type=int)
    p.add_argument("--first-seed",type=int)
    p.add_argument("--last-seed",type=int)
    a=p.parse_args()
    c=Catalog(a.waves,a.first_seed,a.last_seed)
    dest=RUN/(a.name+".jsonl")
    n=0
    with dest.with_suffix(".part").open("w") as f:
        for row in build(c,a.attempts,a.split,a.cap_games):
            f.write(json.dumps(row,separators=(",",":"))+"\n");n+=1
    dest.with_suffix(".part").replace(dest)
    print(n,dest,flush=True)
