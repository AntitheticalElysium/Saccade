"""Summarize update timing, gradients and fixation parity."""
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from saccade.predictive_eye import TRACE

OUT=Path(__file__).resolve().parent/"run"


def gradients(reference,candidate,stage):
    a,b=[torch.load(path/f"grad_{stage}.pt",map_location="cpu",weights_only=True)
         for path in (reference,candidate)]
    maximum=0.
    squares=base=0.
    for x,y in zip(a,b,strict=True):
        if x is None or y is None:
            assert x is y
            continue
        delta=x-y
        maximum=max(maximum,float(delta.abs().max()))
        squares+=float(delta.square().sum())
        base+=float(x.square().sum())
    return dict(max_abs=maximum, relative_l2=(squares/max(base,1e-20))**.5)


def main():
    torch.set_num_threads(2)
    runs={}
    for path in sorted(OUT.glob("*_*_*")):
        log=path/"log.jsonl"
        if not log.exists() or not (path/"grad_last.pt").exists():
            continue
        rows=[json.loads(s) for s in log.read_text().splitlines()]
        if len(rows)<6:
            continue
        runs[path.name]=dict(seconds=median([r["sec_per_update"] for r in rows[1:-1]]),
                              peak_gib=max(r["peak_gib"] for r in rows),
                              g1_first=rows[0]["g1"],g1_last=rows[-1]["g1"])
    parity={}
    for name,value in runs.items():
        steps,variant,order=name.split("_")
        if variant=="baseline" and (order!="d" or f"{steps}_baseline_c" not in runs):
            continue
        preferred=f"{steps}_baseline_{'c' if variant=='baseline' else order}"
        backup=f"{steps}_baseline_d"
        reference=preferred if preferred in runs else backup
        if reference not in runs:
            continue
        a,b=(OUT/reference,OUT/name)
        p,q=(np.fromfile(x/"predictive_gaze.bin",dtype=TRACE) for x in (a,b))
        different=p["window"]!=q["window"]
        parity[name]=dict(reference=reference, first=gradients(a,b,"first"),last=gradients(a,b,"last"),
                          gaze_windows_equal=bool(np.array_equal(p["window"],q["window"])),
                          differing_fixations=int(different.sum()), fixations=len(p),
                          gaze_probability_max_abs=float(np.max(np.abs(p["probability"]-q["probability"]))))
    report=dict(runs=runs,parity=parity)
    (OUT/"timing_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
