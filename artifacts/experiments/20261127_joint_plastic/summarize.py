"""Paired episode bootstrap for the fast-state intervention."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent / "run"


def interval(x, ep):
    ids = np.unique(ep)
    total = np.array([np.sum(x[ep == e]) for e in ids])
    n = np.array([np.sum(ep == e) for e in ids])
    ix = np.random.default_rng(1406).integers(len(ids), size=(5000, len(ids)))
    draw = total[ix].sum(1) / n[ix].sum(1)
    return np.quantile(draw, [.025, .975]).tolist()


def main():
    out, by_arm = {}, {}
    for arm in ("existing", "existing_batched", "joint", "frozen"):
        path=RUN/f"history_{arm}.json"
        if not path.is_file():
            continue
        rows=json.loads(path.read_text())
        by_arm[arm] = rows
        out[arm]={}
        for c in ("A", "B"):
            xs=[x for x in rows if x["slow_history"]==c]
            ep=np.array([x["episode"] for x in xs])
            res={"events":len(xs),"episodes":len(set(ep))}
            for key in ("p2","logit_margin","draw_2","draw_correct"):
                a={}
                for f in ("A","B","reset","off"):
                    if key=="draw_2":
                        a[f]=(np.array([x[f] for x in xs])==2).mean(1)
                    elif key=="draw_correct":
                        a[f]=(np.array([x[f] for x in xs])==np.array([x["inc"] for x in xs])[:,None]).mean(1)
                    else:
                        a[f]=np.array([x[f+"_"+key] for x in xs]).mean(1)
                d=a["B"]-a["A"]
                res[key]={**{f:float(v.mean()) for f,v in a.items()},"delta_B_minus_A":float(d.mean()),"ci95":interval(d,ep)}
            out[arm][c]=res
        g=RUN/f"guard_{'existing' if arm=='existing_batched' else arm}.json"
        if g.is_file():
            gu=json.loads(g.read_text()); n=np.array([x["frames"] for x in gu])
            out[arm]["guard"]={k:float(np.average([x[k] for x in gu],weights=n)) for k in ("map_off","map_with","hud_off","hud_with")}
    if "joint" in by_arm and "frozen" in by_arm:
        joined=defaultdict(dict)
        for arm in ("joint","frozen"):
            for row in by_arm[arm]:
                joined[(row["episode"],row["t"],row["slow_history"])][arm]=row
        contrast={}
        for condition in ("A","B"):
            keys=[k for k,v in joined.items() if k[2]==condition and len(v)==2]
            ep=np.array([k[0] for k in keys])
            contrast[condition]={}
            for metric in ("logit_margin","p2","draw_2"):
                def effect(z):
                    if metric=="draw_2":
                        return np.mean(np.array(z["B"])==2)-np.mean(np.array(z["A"])==2)
                    return np.mean(z["B_"+metric])-np.mean(z["A_"+metric])
                delta=np.array([effect(joined[k]["joint"])-effect(joined[k]["frozen"]) for k in keys])
                contrast[condition][metric]={"events":len(keys),"mean":float(delta.mean()),"ci95":interval(delta,ep)}
        (RUN/"paired_joint_minus_frozen.json").write_text(json.dumps(contrast,indent=2)+"\n")
    (RUN/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    for arm,res in out.items():
        for c in ("A","B"):
            d=res[c]
            print(arm,c,"n",d["events"],"draw 2",d["draw_2"]["A"],d["draw_2"]["B"],"margin delta",d["logit_margin"]["delta_B_minus_A"],d["logit_margin"]["ci95"],"P2 delta",d["p2"]["delta_B_minus_A"])
        print("natural",res.get("guard"))


if __name__=="__main__":
    main()
