"""Quantify the movement-rule judge's errors and the exact branch difficulty."""
import importlib
import json

import numpy as np

from .engine_tape import OUT, distance

R=importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")


def main():
    all_cases={(q["key"],str(q["frame"])):q for q in json.loads((OUT/"held_panel.json").read_text())}
    raw={(q["key"],str(q["frame"])):q for q in json.loads((OUT/"branch_input.json").read_text())}
    with np.load(OUT/"held_baseline_rows.npz") as z:
        sites=z["sites"].tolist()
        model=z["native"][:,0]
        engine=z["truth"][...,:2]
        none=z["noop"][...,:2]
    with np.load(OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as tape:
        offsets=np.r_[0,np.cumsum(tape["lengths"])]
        off={str(k):offsets[i] for i,k in enumerate(tape["keys"])}
        pos=tape["pos"]
    approximate=[]
    keys=[]
    actual=[]
    for e,s in sites:
        q=all_cases[e,s]
        old=raw[e,s]
        k=int(max(q["options"],key=lambda x:x[1])[0])
        a=off[e]+int(s)-1
        xy=pos[a]
        previous=pos[a-1]
        shift=xy-previous
        shift[0]=(shift[0]+112)%224-112
        expected=R.simulate(xy,R.dir_of(shift,1.5),[k]*10,float(np.linalg.norm(shift))) \
            if np.isfinite(shift).all() else np.full((10,2),np.nan)
        approximate.append(expected)
        keys.append(k)
        actual.append(old["actions"]["recorded"][:5])
    approximate=np.asarray(approximate)
    actual=np.asarray(actual)
    held_match=(actual==np.array(keys)[:,None]).all(1)
    truth=distance(model,engine)
    surrogate=distance(model,approximate)
    common=np.isfinite(approximate).all((1,2))
    section={}
    for t in (0,4,9):
        a=truth[common,t]<=8
        b=surrogate[common,t]<=8
        err=distance(approximate[common,t],engine[common,t])
        section[6*(t+1)]=dict(engine_separation_median=float(np.median(distance(engine[:,t],none[:,t]))),
                             approximate_endpoint_median_error=float(np.median(err)),
                             approximate_endpoint_within8=float((err<=8).mean()),
                             native_exact=float(a.mean()),native_surrogate=float(b.mean()),
                             surrogate_false_pass=int((b&~a).sum()),surrogate_false_fail=int((a&~b).sum()))
    result=dict(n=len(model),n_surrogate=int(common.sum()),recorded_first_command_agrees=int((actual[:,0]==np.array(keys)).sum()),
                recorded_all_first_five_agree=int(held_match.sum()),horizons=section)
    (OUT/"exact_judge_eda.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
