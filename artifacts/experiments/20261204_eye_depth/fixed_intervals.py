"""Episode-paired comparisons on the matched original teacher tape."""
import importlib
import json

import numpy as np
import torch

D = importlib.import_module("artifacts.experiments.20261204_eye_depth.depth")


def main():
    torch.set_num_threads(1)
    ck = torch.load(D.B.OUT/"head_120501.pt",map_location="cpu",weights_only=True)
    head = D.F.Readout(len(ck["mean"])).eval().requires_grad_(False)
    head.load_state_dict(ck["head"])
    z = np.load(D.B.OUT/"dev.npz")
    teacher = D.F.policy(D.F.predictions(z["features"],head,ck["mean"],ck["std"]),"joint",
                         ck["select"]["joint"]["temp"]).numpy()
    ep = z["rows"][:,0]
    n = len(np.unique(ep))
    rows = np.random.default_rng(120551).integers(n,size=(4096,n))
    w = np.stack([np.bincount(q,minlength=n) for q in rows])[:,ep]
    base = np.pad(np.cumsum(teacher,axis=1),((0,0),(1,0)))
    features = {}
    for name in D.ARMS:
        p = np.load(D.OUT/f"policy_{name}.npy")
        cdf = np.pad(np.cumsum(p,axis=1),((0,0),(1,0)))
        features[name] = dict(draw=np.maximum(np.minimum(base[:,1:],cdf[:,1:])
                                      - np.maximum(base[:,:-1],cdf[:,:-1]),0).sum(1),
                              mode=(teacher.argmax(1)==p.argmax(1)).astype(float),
                              tv=abs(teacher-p).sum(1)/2,
                              reward=(p*z["value"][:,:,0]).sum(1),
                              visual=(p*z["value"][:,:,1]).sum(1))
    result={}
    for name,ref in (("d2","d1"),("d3","d1"),("d4_empty","d1"),("d4","d4_empty"),("d2_prev","d2")):
        result[f"{name}_vs_{ref}"] = {}
        for key in features[name]:
            delta = features[name][key]-features[ref][key]
            b = (w@delta)/w.sum(1)
            result[f"{name}_vs_{ref}"][key] = [float(delta.mean()),*map(float,np.quantile(b,[.025,.975]))]
    (D.OUT/"fixed_intervals.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
