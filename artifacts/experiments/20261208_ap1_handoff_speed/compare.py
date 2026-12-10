from pathlib import Path
import json
import numpy as np
import torch
from saccade import predictive_eye as PE

OUT=Path(__file__).parent/"run"


def compare(a,b):
    left,right=(torch.load(p/"grad.pt",map_location="cpu",weights_only=True,mmap=True) for p in (a,b))
    err2,ref2,peak=0.,0.,0.
    for x,y in zip(left,right,strict=True):
        assert (x is None)==(y is None)
        if x is None:
            continue
        diff=x-y
        err2+=float(diff.square().sum())
        ref2+=float(x.square().sum())
        peak=max(peak,float(diff.abs().max()))
    ta,tb=(np.fromfile(p/"predictive_gaze.bin",dtype=PE.TRACE) for p in (a,b))
    n=min(len(ta),len(tb))
    ta,tb=ta[:n],tb[:n]
    assert all(np.array_equal(ta[k],tb[k]) for k in ("episode","time"))
    return dict(grad_relative=(err2/ref2)**.5,grad_max=peak,decisions=n,changed=int((ta["window"]!=tb["window"]).sum()),
                max_probability_change=float(abs(ta["probability"]-tb["probability"]).max()))


if __name__=="__main__":
    torch.set_num_threads(2)
    output={}
    for file in sorted(OUT.glob("bench*/result.json")):
        x=json.loads(file.read_text())
        result={k:x[k] for k in ("mean","median","peak_gib","times")}
        name=file.parent.name
        for key in ("acquire","teach"):
            result[key]=float(np.mean([r[key] for r in x["stages"][1:]]))
        ref=OUT/f"bench_{x['steps']}_base_free"
        if not x["pretrain"] and ref!=file.parent and (ref/"grad.pt").exists():
            result.update(compare(ref,file.parent))
        output[name]=result
        print(name, {k:round(v,7) for k,v in result.items() if k!="times"})
    (OUT/"timings.json").write_text(json.dumps(output,indent=2)+"\n")
