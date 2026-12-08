"""Predeclare matched recent-policy and fresh-policy data collection jobs."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
LEVELS=(1,1,1,1,2,3,5,7,9,11,13,14)
POLICIES=("reference","maneuver","danger","progress")


def main():
    run=HERE/"run"
    run.mkdir(exist_ok=True)
    jobs=[]
    for i in range(24):
        seed=22612000+i
        gen=np.random.default_rng([20261203,seed])
        kind=gen.choice(["planner","human","walker"],p=[.45,.40,.15])
        params={"smin":int(gen.integers(2,6)),"eps":float(gen.choice([0,.01,.03,.08])),
                "chase":int(gen.random()<.8),"fruit":int(gen.random()<.8),"react":1,
                "release":0.,"wrong":0.,"ahead":2}
        if kind=="human":
            params.update(react=int(gen.integers(2,5)),release=float(gen.choice([0,.02,.05])),
                          wrong=float(gen.choice([0,.01,.03])))
        for policy in POLICIES:
            cfg=dict(params)
            player=str(kind)
            if policy!="reference":
                player="planner"
                cfg.update(smin=2 if policy!="progress" else 1,eps=.004,chase=1,fruit=1,
                           react=1,release=0.,wrong=0.,ahead=2)
            job=dict(seed=seed,start_level=LEVELS[i%len(LEVELS)],player=player,params=cfg,k=6,max_frames=3_600)
            jobs.append(dict(key=f"density-{seed}-{policy}",policy=policy,job=job,end_after=3600))
    (run/"pilot_jobs.jsonl").write_text("".join(json.dumps(z,separators=(",",":"))+"\n" for z in jobs))


if __name__=="__main__":
    main()
