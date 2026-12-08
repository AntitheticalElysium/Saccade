"""Compare complete self-fed CPU frames with the same warm state and random draws."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .optim import CKPT,E,HERE,compare,load_world,D
from .panels import rollout,warm_game


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--head",required=True,type=Path)
    p.add_argument("--single",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(3)
    model,cfg=load_world(CKPT,torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    t=100
    head=E.load_head(a.head)
    if a.single:
        warm=[warm_game(model,cfg,eps,0,{t})[t]]
        keys=D.episode_fields(eps[0])["actions_taken"][t-1:t+7].numpy()[None]
        def run(active,fast,projection):
            return rollout(model,cfg,warm,keys,active,22542,fast=fast,reuse_projection=projection)
        arms={f"{policy}_{style}":(lambda a=a,f=f,p=p:run(a,f,p))
              for policy,a in (("uniform",None),("learned",head))
              for style,f,p in (("native",False,False),("reuse",True,True))}
        value,timing=compare(arms,4)
        for policy in ("uniform","learned"):
            before,after=(value[f"{policy}_{s}"] for s in ("native","reuse"))
            assert torch.equal(before[2],after[2])
            torch.testing.assert_close(before[0],after[0],atol=.001,rtol=.001)
        result={k:v["median_ms"]/keys.shape[1] for k,v in timing.items()}
        (HERE/"rollout_latency.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result,flush=True)
        return
    size=8
    keys=np.stack([D.episode_fields(e)["actions_taken"][t-1:t+7].numpy() for e in eps[:size]])
    warms=[warm_game(model,cfg,eps,i,{t})[t] for i in range(len(keys))]
    report={}
    for lanes in (1,8):
        for policy in ("uniform","learned"):
            active=head if policy=="learned" else None
            functions={name:(lambda fast=fast,reuse=reuse:rollout(model,cfg,warms[:lanes],keys[:lanes],active,22542,
                                                                   fast=fast,reuse_projection=reuse))
                       for name,fast,reuse in (("reference",False,False),("physical",True,False),("projected",True,True))}
            vals,timing=compare(functions,3)
            ref=vals["reference"]
            for o in vals.values():
                torch.testing.assert_close(o[0],ref[0],rtol=.001,atol=.001)
                assert torch.equal(o[2],ref[2])
            report[f"{lanes}_{policy}"]={"ms_per_committed_frame":{k:v["median_ms"]/(lanes*keys.shape[1]) for k,v in timing.items()},
                                        "max_abs":{k:float((v[0]-ref[0]).abs().max()) for k,v in vals.items()}}
            print(lanes,policy,report[f"{lanes}_{policy}"],flush=True)
    (HERE/"rollout_cost.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
