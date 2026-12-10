"""Day and night, using simulator labels only after the policies finished."""
import numpy as np
import json
from .evaluate import banks
from saccade import data as D
from .paired import ratio, OUT

eps=D.load_split({"data":{"corpus":"artifacts/craftax_support_v2","monitor_fraction":.05}})["dev"]
sites=banks(eps)
with np.load("artifacts/eda/s0/s0_dev_labels.npz") as raw:
    offset=np.r_[0,np.cumsum(raw["ep_T"]+1)]
    lookup={(int(a),int(b)):int(t) for a,b,t in zip(raw["ep_shard"],raw["ep_slot"],offset)}
    light=raw["s_light"]
start=np.asarray([lookup[(eps[i].shard,eps[i].slot)] for i in sites[:,0]])
rng=np.random.default_rng(70114)
n=len(sites)
sample=rng.integers(n,size=(5000,n))
out={}
for name,index in (("natural",1),("ending",2)):
    z=dict(np.load(OUT/f"{name}.npz"))
    np.testing.assert_array_equal(sites[:,0],z["episodes"])
    # The gaze preceding each target sees that source's own illumination.
    ix=start[:,None]+sites[:,index,None]+np.arange(-32,0)
    night=light[ix]<.5
    out[name]={}
    for arm in ("fixed40","fixed80","ramp80"):
        value=z.get(arm,z.get(arm+arm[-2:]))
        delta=value-z["uniform"]
        out[name][arm]={}
        for band,m in (("day",~night),("night",night)):
            use=m&(z["reward"]!=0)&~z["end"]
            out[name][arm][band]=dict(visual=ratio(delta[:,64:],m[:,[-1]],sample),
                                       changed=ratio(delta[:,:32],use,sample),
                                       joint=ratio(delta[:,:32]+delta[:,32:64],m,sample))
            if arm=="fixed40":
                print(name,band,{k:[v["n"],v["delta"],v["ci"]] for k,v in out[name][arm][band].items()})
(OUT/"lighting.json").write_text(json.dumps(out,indent=2)+"\n")
