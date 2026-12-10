"""Frozen pilot screen with the native four-step first-frame sampler and paired factual prefixes."""
import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D
from artifacts.pacman_display.world import load_world
from saccade.train import file_sha256

HERE=Path(__file__).resolve().parent
V2=HERE.parent/"20261204_ap1_pacman_v2/run"
OLD=HERE.parent/"20261206_v3_result_audit"
FIRST=importlib.import_module("artifacts.experiments.20261206_v3_result_audit.first_step")
PAIR=importlib.import_module("artifacts.experiments.20261206_v3_result_audit.pairing")
SHORT=importlib.import_module("artifacts.experiments.20261206_v3_result_audit.short_prefix")
S=PAIR.SCORE


def metrics(panel,tape):
    actor,truth=S.starts_and_targets(panel,("turn","straight"))
    local={}
    for k in ("turn","straight"):
        xy=tape[k]
        dx=S.delta(xy,actor)
        h=S.delta(truth[k][:,0,:2],actor)
        v=np.isfinite(dx).all(-1)
        ratio=S.norm(dx)/S.norm(h)
        local[k]={"ok":v&(S.norm(dx)>=1.5)&(S.aim(dx,h)>=.85),"speed_ratio":ratio,
                  "close8":S.norm(S.delta(xy,truth[k][:,0,:2]))<=8}
    local["both"]=local["turn"]["ok"]&local["straight"]["ok"]
    return local


def study(panel,b,a):
    out={}
    r=metrics(panel,b); q=metrics(panel,a)
    for k in ("turn","straight"):
        u,v=r[k]["ok"],q[k]["ok"]
        good=np.isfinite(r[k]["speed_ratio"])&np.isfinite(q[k]["speed_ratio"])
        out[k]={"n":len(u[0]),"ref_correct":u.sum(1).tolist(),"pilot_correct":v.sum(1).tolist(),
                "diff":PAIR.interval((v.astype(float)-u).mean(0)),
                "ref_speed_median":float(np.median(r[k]["speed_ratio"][good])),
                "pilot_speed_median":float(np.median(q[k]["speed_ratio"][good])),
                "close8_diff":PAIR.interval((q[k]["close8"].astype(float)-r[k]["close8"]).mean(0))}
    out["both"]={"n":len(r["both"][0]),"ref_correct":r["both"].sum(1).tolist(),"pilot_correct":q["both"].sum(1).tolist(),
                 "diff":PAIR.interval((q["both"].astype(float)-r["both"]).mean(0))}
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=("control","dose","noise","caer"))
    p.add_argument("--full",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    ckpt=HERE.parent/f"20261206_steering_culprit/run/pilot_{a.arm}/pilot_{a.arm}.pt"
    model,cfg=load_world(ckpt,torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    native_reader=V2/"diagnose/readers.pt"
    tracker=PAIR.DIAG.Tracker().eval()
    tracker.load_state_dict(torch.load(native_reader,weights_only=True,map_location="cpu")["tracker"])
    panel=json.loads(PAIR.PANEL.read_text())
    cols=("turn","straight")
    with np.load(OLD/("first_v2_partial.npz" if a.full else "short_prefix.npz")) as z:
        baseline={k:z[f"v2_{k}"] for k in cols}
    horizon=16 if a.full else 48
    saved={k:[] for k in cols}
    start=perf_counter()
    for j in range(0,len(panel["trials"]),8):
        rows=panel["trials"][j:j+8]
        warm=[]
        for row in rows:
            i,t=row["source_index"],row["frame"]
            assert eps[i].key==row["key"]
            warm.append(FIRST.P.warm_game(model,cfg,eps,i,{t})[t] if a.full else
                        SHORT.warm_short(model,cfg,eps,i,t,horizon))
        for k in cols:
            commands=[r["branches"][k]["keys"][0] for r in rows]
            if j==0 and k=="turn":
                FIRST.verify(model,cfg,warm,commands)
            with torch.inference_mode():
                v=[tracker.read(FIRST.coarse(model,cfg,warm,commands,s+j,False))[0].numpy() for s in (22631,22643)]
            saved[k].append(np.stack(v))
        if j%24==0: print(a.arm,j+len(rows),"elapsed",round(perf_counter()-start),flush=True)
    pilot={k:np.concatenate(x,1) for k,x in saved.items()}
    floor=PAIR.factual(panel,ckpt,native_reader)
    short={**panel,"horizon":1,"trials":[{**r,"branches":{k:{**b,"states":b["states"][:1]}
            for k,b in r["branches"].items()}} for r in panel["trials"]]}
    contract="full" if a.full else "48frames"
    result={"arm":a.arm,"prefix":contract,"world_sha256":file_sha256(ckpt),"vs_v2":study(panel,baseline,pilot),
            "factual_readout":S.measure(short,floor),"seconds":perf_counter()-start}
    control=HERE/f"motion_control_{contract}.npz"
    if a.arm!="control" and control.exists():
        with np.load(control) as f: result["vs_matched_control"]=study(panel,{k:f[k] for k in cols},pilot)
    np.savez(HERE/f"motion_{a.arm}_{contract}.npz",**pilot)
    (HERE/f"motion_{a.arm}_{contract}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(a.arm,json.dumps(result["vs_v2"]),flush=True)
    if "vs_matched_control" in result: print("vs matched control",result["vs_matched_control"],flush=True)


if __name__=="__main__":
    main()
