"""Measure fixed learned-gaze shares on common factual roots and action tapes."""

import argparse
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.world import load_world


E = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.measure")
F = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.fit_and_read")
C = importlib.import_module("artifacts.experiments.20261206_pacman_eye_cpu.closed")
RATES=(0.,.2,.4,.6,.8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--warm",type=int,default=12)
    p.add_argument("--focus",action="store_true",help="Replay the two highest shares and static controls")
    a=p.parse_args()
    torch.set_num_threads(3)
    model,cfg=load_world(a.checkpoint,torch.device("cpu"))
    assert not model.record.fovea
    head=E.load_head(E.RUN/"local_refit.pt")
    raw=torch.load(E.RUN/"local_refit.pt",weights_only=True,map_location="cpu")
    assert raw["world_sha256"]==T.file_sha256(a.checkpoint)
    summary=F.load("dev")
    cases=[row for row in summary["position"] if row[1]>=E.PAST+a.warm][:a.count]
    assert len(cases)==a.count
    cal=F.load("cal")
    common=json.loads((E.RUN/"common_history.json").read_text())
    fixed=torch.full((49,),.2/49)
    fixed[common["fixed_window_cal"]]+=.8
    with torch.inference_mode():
        marginal=E.probs(head,cal["x"]).mean(0)
    rates=(0.,.6,.8) if a.focus else RATES
    policies={**{r:(None if r==0 else head,r) for r in rates},
              "fixed_cal":(fixed,.8),"cal_frequency_matched":(marginal,.8)}
    eps={e.key:e for e in D.load_split(cfg)["dev"]}
    rng=np.random.default_rng(120668)
    results={k:[] for k in policies}
    start_time=perf_counter()
    for i in range(0,len(cases),3):
        rows=cases[i:i+3]
        state=E.prepare(model,cfg,[(eps[k],t-a.warm,z) for k,t,z in rows],120669+i,extra=a.warm)
        random=torch.tensor(rng.random((len(rows),a.warm+1)))
        target=torch.as_tensor(rng.integers(49,size=len(rows)))
        j=E.PAST+a.warm+1
        future=(state["history"][0][:,j:j+1],torch.randn(state["obs"].g[:,j:j+1].shape,generator=torch.Generator().manual_seed(120670+i)),
                state["history"][2][:,j:j+1])
        for name,(m,rate) in policies.items():
            results[name].append(C.run_policy(model,cfg,state,m,random,a.warm,target,future,120671+i,head,rate))
        if i%12 == 0 or i+len(rows)==len(cases):
            print("rate grid",i+len(rows),"/",len(cases),"elapsed_s",round(perf_counter()-start_time,1),flush=True)
    all_rows={rate:tuple(torch.cat(z) for z in zip(*value)) for rate,value in results.items()}
    uniform=all_rows[0.]
    groups={"all":np.ones(len(cases),bool),"ordinary":np.array([role=="ordinary" for _,_,role in cases]),
            "uncommon":np.array([role=="uncommon_reward" for _,_,role in cases]),
            "terminal":np.array([role=="terminal" for _,_,role in cases])}
    report={"sites":len(cases),"rates":{},"warm":a.warm,"seconds":perf_counter()-start_time}
    for rate,value in all_rows.items():
        y,observed,p,look,marginal,candidate=value
        del p,look,candidate
        d=torch.cat((y-uniform[0],(observed-uniform[1])[:,1:]),-1).numpy()
        report["rates"][str(rate)]={"scores":{group:{name:F.ci(d[mask,j]) for j,name in enumerate(("reward","continuation","visual"))}
                                               for group,mask in groups.items()},
                                    "earlier_acquisition_reward":F.ci((marginal-uniform[4])[:,0]),
                                    "last_look_reward":F.ci((y-marginal)[:,0])}
    report["static_contrasts"]={}
    for rate in (.6,.8):
        a_scores,a_visual,*_=all_rows[rate]
        for control in ("fixed_cal","cal_frequency_matched"):
            b_scores,b_visual,*_=all_rows[control]
            differences=torch.cat((a_scores-b_scores,(a_visual-b_visual)[:,1:]),-1).numpy()
            report["static_contrasts"][f"{rate}_minus_{control}"]={
                metric:F.ci(differences[:,j]) for j,metric in enumerate(("reward","continuation","visual"))}
    output="rate_focus.json" if a.focus else "rate_grid.json"
    (E.RUN/output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v["scores"]["all"] for k,v in report["rates"].items()},indent=2),flush=True)


if __name__=="__main__":
    main()
