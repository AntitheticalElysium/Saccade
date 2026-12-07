"""Read-only CPU game-over audit of the checkpointed predictive gaze heads."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, gaze_rollout as GR, train as T

from .temporal import RUN

GATE = importlib.import_module("artifacts.experiments.20261207_eye_terminal_audit.terminal")


def setup(state, world, name):
    h = GR.Head(2 * world.denoiser.W).eval().requires_grad_(False)
    h.load_state_dict(state[name])
    return h, state["mean"], state["std"], state["settings"]["temperature"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    world, cfg = GATE.V4.load(a.checkpoint, torch.device("cpu"))
    state = torch.load(a.checkpoint, weights_only=False, map_location="cpu", mmap=True)["fixation_controller"]
    heads = {n: setup(state, world, n) for n in ("candidate", "published")}
    split = D.load_split(cfg)
    records = {}
    for part, limit, seed in [("monitor",32,62124),("dev",100,62125)]:
        rows, census = GATE.terminal_sites(split[part], limit, np.random.default_rng(seed))
        if len(rows) != limit:
            raise ValueError(f"Expected {limit} distinct {part} game-overs")
        rows = [GATE.Root(part,i,t,False) for i,t in rows]
        # Full gate-sized CPU replication at 40%. The crossed check uses fixed prefixes of both banks.
        results = {"candidate40": [], "candidate20": [], "published20": []}
        for k in range(0, len(rows), 4):
            rs = rows[k:k+4]
            probes = [("candidate40", "candidate", .4)]
            if k < (16 if part=="monitor" else 24):
                probes += [("candidate20", "candidate", .2), ("published20", "published", .2)]
            for label, head_name, fraction in probes:
                pair = GATE.take_batch(world,cfg,split,rs,heads[head_name],44104+k+(32 if part=="dev" else 0),
                                       0,"mixture",learned_fraction=fraction)
                for i,root in enumerate(rs):
                    results[label].append(dict(game=split[part][root.index].key,time=root.tick,
                                delta=float(np.mean([r["delta"][i] for r in pair])),
                                changed=float(np.mean([r["changed_looks"][i] for r in pair])),
                                p0=float(np.mean([r["base_p"][i] for r in pair])),
                                p1=float(np.mean([r["eye_p"][i] for r in pair]))))
            print(part,k+len(rs),"of",len(rows),flush=True)
        records[part] = {"census": census, "readings": results}
        for key, r in results.items():
            n=len(r)
            dot=np.array([x["delta"] for x in r])
            d=np.random.default_rng(271207).integers(n,size=(4000,n))
            records[part][key]={"games":n,"mean":float(dot.mean()),"lower":float(np.quantile(dot[d].mean(1),.05))}
        n=len(results["candidate20"])
        for tag,left,right in (("published_to_candidate_at20","published20","candidate20"),
                               ("candidate20_to40","candidate20","candidate40")):
            dot=np.array([r["delta"]-b["delta"] for b,r in zip(results[left][:n],results[right][:n],strict=True)])
            d=np.random.default_rng(271207).integers(n,size=(4000,n))
            records[part][tag]={"games":n,"mean":float(dot.mean()),"lower":float(np.quantile(dot[d].mean(1),.05))}
        (RUN/"eye3500"/"terminal-cpu.json").write_text(json.dumps(dict(world_sha256=T.file_sha256(a.checkpoint),
            candidate=state["version"],served=state["served_version"],float32=True,parts=records),indent=2)+"\n")


if __name__=="__main__":
    main()
