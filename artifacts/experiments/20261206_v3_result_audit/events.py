"""Rescore event selectivity from the completed paired native rollout traces."""
import json

import numpy as np

from .pairing import A,EYE,V2


def main():
    report=json.loads((EYE/"events.json").read_text())
    assert not report["smoke"] and report["native_generation"] and report["rollin"]==12
    with np.load(EYE/"events_traces.npz") as t, np.load(V2/"diagnose"/"rollouts.npz") as archive:
        extra={}
        for name,sign,lo,hi in (("deaths","ready",0,67),("energizer","frightened",2,13)):
            eyes=("uniform","learned")
            affected={eye:t[f"{name}_{eye}_{sign}"][:,lo:hi].any(1) for eye in eyes}
            control={eye:t[f"control_{eye}_{sign}"][:,lo:hi].any(1) for eye in eyes}
            event_id,control_id=(archive[f"starts_{x}"][:,0] for x in (name,"control"))
            assert len(event_id)==len(affected["uniform"]) and len(control_id)==len(control["uniform"])
            e=affected["learned"].astype(float)-affected["uniform"]
            c=control["learned"].astype(float)-control["uniform"]
            ids=np.unique(np.r_[event_id,control_id])
            nc=np.bincount(np.searchsorted(ids,control_id),minlength=len(ids))
            ne=np.bincount(np.searchsorted(ids,event_id),minlength=len(ids))
            sc=np.bincount(np.searchsorted(ids,control_id),weights=c,minlength=len(ids))
            se=np.bincount(np.searchsorted(ids,event_id),weights=e,minlength=len(ids))
            draws=np.random.default_rng(22654).integers(len(ids),size=(10000,len(ids)))
            net=se[draws].sum(1)/ne[draws].sum(1)-sc[draws].sum(1)/nc[draws].sum(1)
            extra[name]={"event_hits":{eye:int(affected[eye].sum()) for eye in eyes},
                         "control_hits":{eye:int(control[eye].sum()) for eye in eyes},
                         "event_selectivity":{eye:float(affected[eye].mean()-control[eye].mean()) for eye in eyes},
                         "corrected_difference":[float(e.mean()-c.mean()),*np.quantile(net,[.025,.975]).tolist()]}
    (A/"event_selectivity.json").write_text(json.dumps({"direct":report["events"],"contrast":extra},indent=2)+"\n")
    print(json.dumps(extra,indent=2),flush=True)


if __name__=="__main__":
    main()
