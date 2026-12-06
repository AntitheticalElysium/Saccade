"""Keep the exact head and current inputs fixed, then remove only its direct history."""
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
    src = np.load(D.B.OUT/"dev.npz")
    no_history = np.load(D.OUT/"d8_empty_dev.npy")[:,:,:len(ck["mean"])].copy()
    temp = ck["select"]["joint"]["temp"]
    source = [src["features"],no_history]
    native,empty = [D.F.policy(D.F.predictions(x,head,ck["mean"],ck["std"]),"joint",temp).numpy() for x in source]
    a,b=[np.pad(np.cumsum(t,1),((0,0),(1,0))) for t in (native,empty)]
    agree = np.maximum(np.minimum(a[:,1:],b[:,1:])-np.maximum(a[:,:-1],b[:,:-1]),0).sum(1)
    out = dict(same_draw=float(agree.mean()),same_mode=float((native.argmax(1)==empty.argmax(1)).mean()),
               tv=float(abs(native-empty).sum(1).mean()/2),
               score=D.F.summaries(empty,src["value"],{"full":native,"chooser":src["chooser"]},src["rows"]))
    (D.OUT/"history_effect.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="score"}),flush=True)


if __name__=="__main__":
    main()
