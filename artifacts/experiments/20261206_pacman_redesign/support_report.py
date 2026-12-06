"""Measure balanced event windows and prepare a small render/loader preview."""
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.optimize import linprog

from .compare import HERE,RUN,DISPLAY,ENDPOINTS,counts,pilot,historical,rate,read


def main():
    specs=json.loads((RUN/"clip_jobs.json").read_text())
    rows=read(RUN/"clips.jsonl")
    assert len(rows)==len(specs)==96
    available={r["key"]:r for r in specs}
    by_key={r["key"]:r for r in rows}
    assert set(available)==set(by_key)
    for r in rows:
        q=available[r["key"]]
        assert r["c"]["observation"]+1==q["end"]-q["begin"]
        assert r["stratum"]==q["stratum"] and r["side"]==q["side"]
    folds={}
    baseline=historical()["v2"]["per_million"]
    families,envelope=pilot(baseline)
    clips={}
    for name in sorted({r["stratum"] for r in rows})+["all"]:
        group=[r for r in rows if r["stratum"]==name or name=="all"]
        for side in ("event","control","both"):
            select=[r for r in group if r["side"]==side or side=="both"]
            c=counts(select)
            n=c["observation"]+len(select)
            clips[name+"/"+side]={"windows":len(select),"unique_seed_families":len({available[r["key"]]["seed"] for r in select}),
                "events":dict(c),"observations":n,"per_million":rate(c,n)}
    spectra={k:g for k,g in families.items() if k in ("maneuver","danger","progress")}
    spectra.update({"balanced-"+k.split("/")[0]:g for k,g in clips.items() if k.endswith("/both") and not k.startswith("all/")})
    lex=list(spectra)
    m=np.array([[spectra[k]["per_million"].get(ev,0.)/baseline[ev] for k in lex] for ev in ENDPOINTS])
    # Keep at least 60% of observation slots inside complete games in this illustrative frontier.
    # Optimization uses pilot rates, so production must pass its own disjoint measurements.
    mask=[-1.,-1.,-1.,*([0.]*(len(lex)-3)),0.]
    opt=linprog([0.]*len(lex)+[-1.],A_ub=[*np.column_stack((-m,np.ones(len(ENDPOINTS)))),mask],
        b_ub=[*([0.]*len(ENDPOINTS)),-.6],A_eq=[[*([1.]*len(lex)),0.]],b_eq=[1.],
        bounds=[(0.,1.)]*len(lex)+[(0.,None)],method="highs")
    assert opt.success
    folds={"minimum_full_game_share":.6,"minimum_rate_fold":float(opt.x[-1]),
           "frame_shares":dict(zip(lex,opt.x[:-1].tolist())),"rates_relative_to_v2":dict(zip(ENDPOINTS,(m@opt.x[:-1]).tolist()))}
    all_forks=[r for f in sorted(RUN.glob("fork_[01].jsonl")) for r in read(f)]
    spec={r["key"]:r for r in read(RUN/"fork_jobs.jsonl")}
    assert len(spec)==len(all_forks)==144 and {x["key"] for x in all_forks}==set(spec)
    accepted=[r for r in all_forks if r["accepted"]]
    metrics={"tested":len(all_forks),"verified":len(accepted),"strict":sum(r["strict"] for r in accepted),
      "parent_traces":len({r["parent"] for r in accepted}),"seed_families":len({r["seed"] for r in accepted}),
      "median_first_separation_px":float(np.median([x["separation"] for x in accepted]))}
    (HERE/"support_coverage.json").write_text(json.dumps(dict(windows=clips,forks=metrics,illustrative_combined_frontier=folds),indent=2)+"\n")
    with (HERE/"support_windows.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(("group","windows","observations","event","count","per_million","fold_vs_v2"))
        for label,g in clips.items():
            for ev in DISPLAY:
                value=g["per_million"].get(ev,0)
                w.writerow((label,g["windows"],g["observations"],ev,g["events"].get(ev,0),value,value/baseline[ev] if baseline.get(ev,0) else ""))
    # Render one real event/control pair of each stratum, plus two continuations from one identical fork.
    jobs=[]
    for label in sorted({q["stratum"] for q in specs}):
        for kind in ("event","control"):
            jobs.append(next(r for r in specs if r["stratum"]==label and r["side"]==kind))
    fork=next(r for r in accepted if r["strict"] and all(len(q)==24 for q in r["paths"].values()))
    original={r["key"]:r for f in sorted(RUN.glob("detail_[01].jsonl")) for r in read(f)}
    row=spec[fork["key"]]
    source=np.array(original[fork["parent"]]["stream"])
    t=fork["t"]; begin=t-48
    for kind,path in fork["paths"].items():
        z=np.vstack((source[begin:t],path))
        jobs.append(dict(key=f"matched-{kind}-{fork['key']}",job=row["job"],stratum="exact_straight_turn",side=kind,
            parent=fork["parent"],seed=fork["seed"],begin=begin,end=t+len(path),
            before=source[1:begin+1,0].tolist(),actions=z[1:,0].tolist(),score=z[:,1].tolist(),
            lives=z[:,2].tolist(),level=z[:,3].tolist(),phase=z[:,4].tolist()))
    (RUN/"pixel_jobs.json").write_text(json.dumps(jobs,separators=(",",":"))+"\n")
    print(metrics,folds,flush=True)
    for k,g in clips.items():
        if k.endswith("/both"):
            print(k,g["windows"],g["observations"],
                 {ev:g["events"].get(ev,0) for ev in ENDPOINTS},flush=True)

if __name__=="__main__":
    main()
