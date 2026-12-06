"""Reuse current physical K/V for every alternative crop with matched future credit."""
import json

import numpy as np
import torch

from .optim import CKPT, E, HERE, baseline_labels, compare, load_world, reuse_labels


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    model,cfg=load_world(CKPT,torch.device("cpu"))
    gen=torch.Generator().manual_seed(22564)
    sites=E.panel(cfg,"train",18)[15:]
    state=E.prepare(model,cfg,sites,22563)
    report={}
    for n in (4,16,49):
        windows=torch.stack([torch.randperm(49,generator=gen)[:n] for _ in sites])
        probes=torch.randint(49,(len(sites),),generator=gen)
        batching=8 if n==4 else 4
        arms={"native":lambda:baseline_labels(model,cfg,state,windows,probes),
              "reuse_sharp":lambda:reuse_labels(model,cfg,state,windows,probes,batch=batching),
              "share_physical":lambda:reuse_labels(model,cfg,state,windows,probes,batch=batching,share_current=True)}
        values,time=compare(arms,4)
        ref=values["native"]
        error={k:[float((x-y).abs().max()) for x,y in zip(ref,z)] for k,z in values.items()}
        for z in values.values():
            for x,y in zip(ref,z):
                torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)
        report[str(n)]={"timing":time,"max_abs":error}
        print(n,{k:round(v["median_ms"],1) for k,v in time.items()},error,flush=True)
    (HERE/"teacher_sharing.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
