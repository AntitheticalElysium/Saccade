"""Summarize audit evidence, including numerical differences rather than calling unequal states exact."""
import json
from dataclasses import fields,is_dataclass
from pathlib import Path
import torch

P=Path(__file__).resolve().parent


def delta(a,b):
    d={"max_abs":0.,"squared_difference":0.,"squared_reference":0.,"floating_tensors":0,"exact":True}
    def walk(x,y):
        if isinstance(x,torch.Tensor):
            d["exact"] &= torch.equal(x,y)
            if x.is_floating_point():
                t=x.double()-y.double()
                d["max_abs"]=max(d["max_abs"],float(t.abs().max()))
                d["squared_difference"]+=float(t.square().sum());d["squared_reference"]+=float(x.double().square().sum())
                d["floating_tensors"]+=1
        elif is_dataclass(x):
            for f in fields(x):walk(getattr(x,f.name),getattr(y,f.name))
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:walk(x[k],y[k])
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y)
            for xx,yy in zip(x,y):walk(xx,yy)
        else:d["exact"] &= x==y
    walk(a,b)
    d["relative_l2"]=(d["squared_difference"]/d["squared_reference"])**.5 if d["squared_reference"] else 0.
    return d


def logs(p):
    return {r["update"]:r for line in p.read_text().splitlines() if "grad_norm" in (r:=json.loads(line))}


def main():
    historical=logs(P.parents[2]/"artifacts/saccade_m0/p1_world1/log.jsonl")
    canonical=logs(P/"runs/canonical_verified_r2/log.jsonl");unguided=logs(P/"runs/unguided_r2/log.jsonl")
    keys=("grad_norm","g1","change","tsp","rec","reward","cont")
    report={"launcher_unguided_matches_historical_update25":all(unguided[25][k]==historical[25][k] for k in keys),
            "canonical_vs_unguided_max_metric_difference_25_updates":{k:max(abs(canonical[i][k]-unguided[i][k]) for i in canonical) for k in keys}}
    a=torch.load(P/"runs/guided-short_r2/latest.pt",weights_only=False,map_location="cpu")
    for name in ("resumed-short_r2","resume-existing_r2"):
        b=torch.load(P/"runs"/name/"latest.pt",weights_only=False,map_location="cpu")
        report[name]={k:delta(a[k],b[k]) for k in ("model","opt","streams","carry","cache","state","rng")}
    (P/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=="__main__":main()
