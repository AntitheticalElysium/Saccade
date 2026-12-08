"""Compare saved sealed projections with the matched v2-control continuation."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
SAVED=HERE.parent/"20261206_steering_culprit/run"
N=96
DRAW=np.random.default_rng(22726).integers(N,size=(10000,N))

def paired_interval(x):
    return [float(x.mean()),*map(float,np.quantile(x[DRAW].mean(1),[.025,.975]))]

def read(path):
    rows=json.loads(path.read_text())
    assert len(rows)==N
    ids=np.array([(r["turn_key"],r["straight_key"]) for r in rows])
    out={}
    for sig in (0,2,4):
        t,s,ts,st=(np.array([r[f"lambda_{route}_tau{sig}"] for r in rows]) for route in ("TT","SS","TS","ST"))
        out[sig]={"turn":t,"straight":s,"separation":t-s,
                  "own_endpoint_abs_error":.5*(np.abs(1-t)+np.abs(s)),
                  "endpoint_pair_correct":((t>.5)&(s<.5)).astype(float),
                  "direct_key_effect":ts-s,"mamba_key_effect":st-s}
    return ids,out

def main():
    sources={"v2":SAVED/"probe_key_v2_ckpt_10.json","v3":SAVED/"probe_key_v3_ckpt_10.json"}
    sources.update({p.stem.removeprefix("probe_key_v2_pilot_"):p for p in SAVED.glob("probe_key_v2_pilot_*.json")})
    iv,baseline=read(sources["v2"])
    refs={"vs_v2":baseline}
    if "control" in sources: refs["vs_continuation_control"]=read(sources["control"])[1]
    out={}
    for arm,path in sources.items():
        ids,a=read(path)
        np.testing.assert_array_equal(ids,iv)
        out[arm]={str(s):{"mean":{k:float(v.mean()) for k,v in d.items()},
                          **{label:{k:paired_interval(v-r[s][k]) for k,v in d.items()} for label,r in refs.items()}}
                  for s,d in a.items()}
        print(arm,{k:round(v,4) for k,v in out[arm]["0"]["mean"].items()},flush=True)
    (HERE/"projection_audit.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
