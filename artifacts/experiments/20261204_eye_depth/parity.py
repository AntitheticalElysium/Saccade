"""Check eye rollouts after moving input-only work into a shared prefill."""
import argparse
import importlib
import json
import sys

import numpy as np
import torch

ARGS = sys.argv[1:]
U = importlib.import_module("artifacts.experiments.20261204_eye_depth.timing")
D,T,P,R,E,TR,DEV = U.D,U.T,U.P,U.R,U.E,U.TR,U.DEV


@torch.no_grad()
def main(arm):
    torch.set_num_threads(2)
    model,cfg,_ = T.B.load()
    state,streams,_ = P.B.fixed_input(model,cfg)
    carry,belief,record = state["carry"],state["cache"],state["record"]
    reference,optimized = U.Selector(arm),U.Selector(arm,prefill=True)
    pair = [("prefill",reference,optimized)]
    if arm=="d4_empty":
        pair.append(("writer",U.Selector("d4",layout=True),U.Selector("d4")))
    result=[]
    for i in range(4):
        chunk = streams.next(T.STEPS)
        data = TR.tensors(chunk,DEV)
        with TR.autocast(DEV,cfg):
            obs = E.periphery(model.perception,data["frames"])
        up = T.BASE_UPDATE+129+i
        u = torch.rand((len(obs[0]),T.STEPS),device=DEV,dtype=torch.float64,
                       generator=torch.Generator(device=DEV).manual_seed(T.SEED+up))
        args = model,cfg,chunk,data,obs,carry,belief,record,u,None,up,False
        rec = {"chunk":i,"resets":int(np.sum(chunk["first"][:,8:]))}
        for name,a,b in pair:
            l,lp = a(*args)
            r,rp = b(*args)
            rec[name] = dict(count=l.numel(),changed=int((l!=r).sum()),
                             tv=float((lp-rp).abs().sum(-1).mean()/2),
                             max_prob=float((lp-rp).abs().max()))
        result.append(rec)
        print(rec,flush=True)
    name = "parity" if arm=="d4_empty" else f"parity_{arm}"
    (D.OUT/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm",choices=("d4_empty",*D.DEEP,"d8_native"),default="d4_empty")
    main(parser.parse_args(ARGS).arm)
