"""Compare scoring every look with drawing the uniform/learned branch first."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .optim import C, CKPT, E, HERE, M, compare, load_world
from .panels import CLOSED


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head",type=Path,required=True)
    a=parser.parse_args()
    torch.set_num_threads(3)
    model,cfg=load_world(CKPT,torch.device("cpu"))
    den=model.denoiser
    head=E.load_head(a.head)
    s=E.prepare(model,cfg,E.panel(cfg,"train",8),22581)
    tc=cfg["edm"]["shortcut"]["context_signal"]
    act=s["data"]["prev_action"][:,E.PAST:E.PAST+1]
    p,_,v=s["inputs"]
    x=(p,v,s["mem"][1],torch.full_like(act,M.shortcut_code(tc,den.k_max.bit_length()-1,den.k_max)),act,s["mem"][0])
    gen=torch.Generator().manual_seed(22582)
    report={}
    for size in (1,16):
        rr=torch.arange(size)%len(p)
        data=tuple(z[rr] for z in x)
        coin=torch.rand((12,size),generator=gen)
        draw=torch.rand((12,size),generator=gen)
        prior=(draw*49).long()
        for rate in (.2,.8):
            todo=coin<rate
            indices=[r.nonzero().flatten() for r in todo]
            def all_scores():
                selected=[]
                for j in range(len(todo)):
                    prob=E.probs(head,E.features(den,*data),1.)
                    selected.append(torch.where(todo[j],CLOSED.draw(prob,draw[j]),prior[j]))
                return torch.stack(selected)
            def learned_only():
                selected=prior.clone()
                for j,ids in enumerate(indices):
                    if len(ids):
                        prob=E.probs(head,E.features(den,*(z.index_select(0,ids) for z in data)),1.)
                        selected[j,ids]=CLOSED.draw(prob,draw[j,ids])
                return selected
            val,times=compare({"compute_all":all_scores,"skip_uniform":learned_only},4)
            assert torch.equal(*val.values())
            report[f"{size}_{rate}"]={"actual_learned":float(todo.float().mean()),"timing":times,
                                     "identical_fixations":True}
            print(size,rate,{k:round(v["median_ms"],2) for k,v in times.items()},flush=True)
    (HERE/"mixture.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
