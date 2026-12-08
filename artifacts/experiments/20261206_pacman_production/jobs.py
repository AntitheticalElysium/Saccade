"""Deterministic, disjoint fresh source waves. No old observation is copied."""
import argparse
import json
from pathlib import Path

import numpy as np

RUN=Path(__file__).resolve().parent/"run"
POLICIES=("maneuver","danger","progress","hunt","latefruit")
BASES={"calibration":24000000,"train1":24100000,"train2":24200000,"train3":24300000,
       "dev":24400000,"final":24500000,"monitor":24600000,"train4":24700000,"train5":24800000}


def build(wave,n):
    rng=np.random.default_rng(BASES[wave])
    for i in range(n):
        role="complete" if i%2==0 else "support"
        if wave=="train2":
            policy=("fruitwatch","restart")[(i//2)%2]
        elif wave=="train3":
            policy=("junctions","restart","restart")[(i//2)%3]
            if role=="support":role="dense" if policy=="junctions" else "event"
        elif wave=="train4":
            policy="release"
            if role=="support":role="dense"
        elif wave=="train5":
            policy="sustained_release"
            if role=="support":role="dense"
        else:
            policy=POLICIES[(i//2)%len(POLICIES)]
        level=1 if rng.random()<.68 else int(rng.choice((2,3,5,7,9,11,13,16)))
        if policy=="hunt":
            level=int(rng.choice((1,1,1,1,2,3,5)))
        if policy=="latefruit":
            level=int(rng.choice((9,11,11,12,13,13,14,16,17)))
        if policy=="fruitwatch":
            level=int(rng.choice((1,1,2,3,5,7,9,11,13,16)))
        if policy=="restart":
            level=int(rng.choice((1,2,3,5,7,9,11,13)))
        actual={"latefruit":"progress","junctions":"maneuver","release":"maneuver",
                "sustained_release":"maneuver"}.get(policy,policy)
        cfg={"smin": 1 if policy in ("hunt","progress","latefruit") else 2+int(i%3==0),
             "eps":float(rng.choice((0.,.002,.006))),"chase":1,"fruit":1,
             "react":1,"release":0.,"wrong":0.,"ahead":int(rng.choice((1,2,3)))}
        if policy=="fruitwatch":cfg["fruit"]=0
        if policy=="junctions":cfg.update(turn_chance=.95,reverse_chance=.030,release_chance=.015)
        if policy=="release":cfg.update(release_chance=(.085,.105,.125)[(i//2)%3])
        if policy=="sustained_release":
            lo,hi=((3,12),(6,16),(10,20))[(i//2)%3]
            cfg.update(release_chance=(.065,.080,.095)[(i//6)%3],release_min=lo,release_max=hi)
        seed=BASES[wave]+i
        job=dict(seed=seed,start_level=level,player="planner",params=cfg,k=6,max_frames=4600)
        yield dict(key=f"pc4-{seed}",policy=actual,profile=policy,wave=wave,role=role,job=job,end_after=4600)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("wave",choices=BASES);p.add_argument("n",type=int)
    a=p.parse_args()
    if not 1<=a.n<100_000:p.error("Wave sizes must fit the disjoint seed ranges")
    RUN.mkdir(exist_ok=True)
    target=RUN/f"{a.wave}_jobs.jsonl"
    text="".join(json.dumps(x,separators=(",",":"))+"\n" for x in build(a.wave,a.n))
    if target.exists(): assert target.read_text()==text
    else: target.write_text(text)
