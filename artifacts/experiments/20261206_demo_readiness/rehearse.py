"""Choose a reproducible demo rehearsal start using the actual v2 display reader."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.readers import StateReader, V2_WORLD
from artifacts.pacman_display.world import WorldSession, load_world

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
PANEL=EXPS/"20261205_pacman_v3_data/run/sealed_dev_panel.json"
READER=EXPS/"20261205_remake_display/run/display_ghosts.pt"
TAPE=EXPS/"20261206_ap1_pacman_v3/run/sealed_v2_ckpt_10.npz"
S=importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.score")
F=importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.dream_gate")


def seed_report(world,reader,keys):
    initial=reader.read(world.initial_tokens[None])[0]
    r=initial
    moves,phase,timings,ghosts=[],[],[],[]
    for key in keys:
        begin=perf_counter()
        x=world.step(int(key))
        horizon=perf_counter()
        r=reader.read(x.periphery[None],previous=r['pac'])[0]
        moved=perf_counter()
        moves.append(r["pac"])
        phase.append(r["phase"])
        ghosts.append(sum(g is not None for g in r["ghosts"])+len(r["frightened"]))
        timings.append((horizon-begin,moved-horizon))
        if x.terminal:
            break
    return {"first":moves[0],"positions":moves,"visible":sum(z is not None for z in moves),
            "active":phase.count(0),"min_actors":min(ghosts),"steps":len(moves),"terminal":world.terminal,
            "warm_actor_visible":initial["pac"] is not None,"world_and_read_ms":(1000*np.median(timings,0)).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count",type=int,default=10)
    p.add_argument("--steps",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(4)
    panel=json.loads(PANEL.read_text())
    want=np.array([(r["key"],str(r["frame"])) for r in panel["trials"]])
    anchor,truth=S.starts_and_targets(panel,("turn","straight"))
    signs={k:S.delta(truth[k][:,0,:2],anchor) for k in truth}
    with np.load(TAPE) as previous:
        np.testing.assert_array_equal(previous["sites"].astype(str),want)
        valid=np.ones(len(anchor),bool)
        for k in signs:
            motion=S.delta(previous[k][:,0],anchor)
            valid&=np.isfinite(motion).all(1)&(S.norm(motion)>=1.5)&(S.aim(motion,signs[k])>=.85)
    index=np.flatnonzero(valid)[:a.count]
    reader=StateReader(READER,"cpu")
    model,cfg=load_world(V2_WORLD,torch.device("cpu"),reader.world_sha256)
    eps=D.load_split(cfg)["dev"]
    results=[]
    for i in index.tolist():
        r=panel["trials"][i]
        ep,t=r["source_index"],r["frame"]
        assert eps[ep].key==r["key"]
        by_seed={}
        for j,seed in enumerate((1206+i,1206+i+1009)):
            base=WorldSession(model,cfg,eps,ep,t,seed)
            by_seed[str(seed)]={}
            for name in signs:
                keys=r["branches"][name]["keys"][:a.steps]
                v=seed_report(F.fork(base),reader,keys)
                move=S.delta(np.asarray(v["first"],float),anchor[i]) if v["first"] is not None else np.zeros(2)
                v["correct_direction"]=bool(S.norm(move)>=1.5 and S.aim(move,signs[name][i])>=.85)
                v["first_engine_error"]=None if v["first"] is None else float(S.norm(S.delta(v["first"],truth[name][i,0,:2])))
                v["commands"]=keys
                by_seed[str(seed)][name]=v
        result={"episode":ep,"key":r["key"],"prefix":t,"sealed_index":i,"first_engine_direction":r["heading"],"trials":by_seed}
        results.append(result)
        print(ep,t,[(s,a["turn"]["correct_direction"],a["straight"]["correct_direction"]) for s,a in by_seed.items()],flush=True)
    def rank(x):
        arms=[v for seed in x["trials"].values() for v in seed.values()]
        return (sum(all(a["correct_direction"] for a in s.values()) for s in x["trials"].values()),
                sum(x["correct_direction"] for x in arms),sum(x["active"] for x in arms),
                sum(x["visible"] for x in arms),sum(x["min_actors"] for x in arms))
    order=sorted(results,key=rank,reverse=True)
    report={"checkpoint_sha256":T.file_sha256(V2_WORLD),"reader_sha256":T.file_sha256(READER),
            "panel_sha256":T.file_sha256(PANEL),"selection":"First 10 of v2's already-successful pairs, explicitly a demo rehearsal.",
            "starts":len(results),"selected":order[0],"ranking":order}
    (HERE/"rehearsal.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(order[0],indent=2),flush=True)


if __name__=="__main__":
    main()
