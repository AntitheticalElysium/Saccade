"""Matched between-arm differences over the common DEV panel."""
import json
from pathlib import Path
import importlib

import numpy as np
import torch

N = importlib.import_module("artifacts.experiments.20261203_mamba_credit.run_native")
F = N.F
OUT = Path(__file__).resolve().parent / "run"
d = torch.load(N.C.OUT/"dev.pt",mmap=True,map_location="cpu",weights_only=True)
ep = d["ep"].numpy()
panel = F.A.Panel(ep)
chosen = np.zeros((len(ep),81),bool)
np.put_along_axis(chosen,d["cells"].numpy(),True,axis=1)
occ = chosen & d["occupied"].numpy()
targets = occ.sum(1)
mask_night = (d["kind"].numpy()==2) & d["night"].numpy() & (targets>0)
mask_uniform = d["kind"].numpy()==0


def rows(data, section):
    return (data.mean(-1) if section=="uniform" else
            (data*occ[:,None]).sum(-1) / np.maximum(1,targets[:,None]))


def run():
    modes = ("baseline",*N.ARMS)
    measurements = {arm:dict(np.load(OUT/f"{arm}.npz")) for arm in modes}
    contrasts = (("open","frozen"),("visual","open"),("all","visual"))
    doc = {}
    for metric in ("nll","mse"):
        doc[metric] = {}
        for section, mask in (("uniform",mask_uniform),("night_creatures",mask_night)):
            a = {k:rows(v[metric],section) for k,v in measurements.items()}
            doc[metric][section] = {
                "arms":{k:panel.paired(*z.T,mask) for k,z in a.items()},
                "contrasts":{f"{x}_vs_{y}":dict(
                    gain_delta=panel.mean((a[x][:,1]-a[x][:,0])-(a[y][:,1]-a[y][:,0]),mask),
                    fine_loss_delta=panel.mean(a[x][:,0]-a[y][:,0],mask),
                    blur_loss_delta=panel.mean(a[x][:,1]-a[y][:,1],mask),
                ) for x,y in contrasts}
            }
    (OUT.parent/"comparison.json").write_text(json.dumps(doc,indent=2)+"\n")
    for metric, group in doc.items():
        for k,v in group.items():
            print(metric,k,"arms", {a:o["b_minus_f"] for a,o in v["arms"].items()})
            print(k,"contrasts", v["contrasts"])


if __name__=="__main__":
    run()
