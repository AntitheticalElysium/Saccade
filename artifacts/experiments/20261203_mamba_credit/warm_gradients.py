"""Audit the same loss directions on P1.5's real warm continuation."""
import importlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

N = importlib.import_module("artifacts.experiments.20261203_mamba_credit.run_native")
P = importlib.import_module("artifacts.experiments.20261123_step_costs.training_perf")


def run():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    E, D, M = N.E, N.D, N.M
    dev = N.DEV
    saved = torch.load(E.ROOT / E.CFG["start"],map_location="cpu",mmap=True,weights_only=False)
    cfg, PFX = saved["cfg"], saved["cfg"]["data"]["context_prefix"]
    seed = saved["world_seed"]
    frames = 64
    path = Path(__file__).resolve().parent/"run"
    with tempfile.TemporaryDirectory(prefix="warm_",dir=path) as scratch:
        model,_,streams,ctrl,carry,cache,record,_ = P.initialize(saved,cfg,scratch,"native",frames)
        model.eval().requires_grad_(False)
        model.belief.requires_grad_(True)
        weights = {k:float(g) for k,g in zip(model.harmoniser.groups,model.harmoniser.log_sigma.neg().exp())}
        runs = []
        for j in range(2):
            raw = streams.next(frames)
            ctrl.prepare(raw,streams)
            update = int(saved["state"]["update"])+j+1
            boot = E.TR.bootstrap_rows(cfg,seed,update)
            for lane in np.array_split(np.arange(16),4):
                r = torch.as_tensor(lane,device=dev)
                rows = D.select(raw,lane)
                cs = M.carry_rows(carry,r)
                rec = record[r]
                c = E.TR.tensors(rows,dev)
                valid = (~c["first"][:,-2:]).all(1) & c["valid"][:,-2:].all(1)
                with torch.no_grad(), E.TR.autocast(dev,cfg):
                    obs = model.perception(c["frames"],c["fixation"])
                    _, rst = model.record.scan(obs.p,c["first"],rec)
                    index = slice(PFX,-2)
                    seq = c["first"][:,index].long().cumsum(1).repeat_interleave(2,1)
                    hist = M.Percept(*(v[:,index] for v in obs.parts()), obs.fix[:,index])
                    tokens = model.belief.tokens(model.belief.percept_embed(hist,rst[:,index]),
                      *(c[k][:,index] for k in ("reward","terminated","action")))
                    _, before = model.belief(tokens,cs,seq)
                if bool(valid.any()):
                    idx = torch.nonzero(valid).flatten()
                    target = weights["G2"] * N.target_loss(
                        model,cfg,{k:v[idx] for k,v in c.items()},
                        M.Percept(*(v[idx] for v in obs.parts()), obs.fix[idx]),rst[idx], M.carry_rows(before,idx))
                    terms, after, bp, rr = E.TR.p1_losses(model,rows,cs,cache[r],None,cfg,
                                 boot[lane],update,record=rec,gaze=E.TR.gaze_rows(ctrl,lane,frames))
                    groups = {k:v*weights[k] for k,v in E.TR.groups(terms).items()}
                    results = N.gradients(model,target,groups)
                    runs.append(dict(loss={k:float(v.detach()) for k,v in groups.items()}, gradients=results))
                    print("warm",j,lane.tolist(),results["mixers"]["head_sum"],flush=True)
                    del target, groups, terms
                else:
                    with torch.no_grad():
                        _, after,bp,rr = E.TR.p1_losses(model,rows,cs,cache[r],None,cfg,
                                 boot[lane],update,record=rec,gaze=E.TR.gaze_rows(ctrl,lane,frames))
                M.carry_put(carry,r,after)
                cache[r], record[r] = bp, rr
        (path/"warm_gradients.json").write_text(json.dumps(dict(weights=weights,batches=runs),indent=2)+"\n")
        print("peak",torch.cuda.max_memory_allocated()/2**30,flush=True)


if __name__=="__main__":
    run()
