"""Publish exact historical exposure baselines and the fresh policy pilot's measured frontier."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"
CENSUS=HERE.parent/"20261206_pacman_census"
ENDPOINTS=("open_junction_legal_turn_executed","reversal_frame","death","ready_restart",
           "fruit_eaten","ghost_eaten","maze_clear","game_over")
DISPLAY=("right_angle_frame","open_junction_legal_turn_requested",*ENDPOINTS,"stationary_active","energizer_eaten",
         "extra_life","fruit_eaten_cherry","fruit_eaten_strawberry","fruit_eaten_orange","fruit_eaten_apple",
         "fruit_eaten_melon","fruit_eaten_galaxian","fruit_eaten_bell","fruit_eaten_key")
NATIVE_ONLY={*(f"death_by_{g}" for g in ("blinky","pinky","inky","clyde")),
             *(f"{a}_with_{b}" for a in ("right_angle","reversal") for b in ("new_key","held_key","release","other_key")),
             "play_command_chase_frames","play_command_scatter_frames"}


def read(path):
    return [json.loads(z) for z in path.read_text().splitlines()]


def counts(rows,target="c"):
    return sum((Counter(r[target]) for r in rows),Counter())


def rate(events,observations):
    return {k:v*1e6/observations for k,v in events.items() if not k.startswith(("J:","T:"))}


def historical():
    state=json.loads((HERE/"stream_counts.json").read_text())
    tails=read(RUN/"partial.jsonl")
    expected=json.loads((HERE/"partial_windows.json").read_text())
    assert {x["key"] for x in tails}=={x["key"] for x in expected}
    result={}
    for name,r in state.items():
        partial=[z for z in tails if z["model"]==name]
        c=Counter(r["complete_episode_counts"])+counts(partial)
        assert c["observation"]+r["full_episodes"]+r["partial_episodes"]==r["source"]["all"]
        for k in NATIVE_ONLY:
            if name=="v3": c.pop(k,None)
        result[name]={"observations":r["source"]["all"],"events":dict(c),"per_million":rate(c,r["source"]["all"]),
                      "source":r["source"],"distinct_episodes":r["unique_seen_episodes"]}
    v1=sum((read(x) for x in sorted(RUN.glob("v1_[01].jsonl"))),[])
    if v1:
        assert len(v1)==450 and len({r["key"] for r in v1})==450
        assert not any(RUN.glob("v1_*.fail"))
        old=[x for x in v1 if x["split"]=="train"]
        assert sum(x["c"]["observation"] for x in v1)==1_468_257
        c=counts(old); obs=c["observation"]+len(old)
        result["v1_train_census"]={"observations":obs,"events":dict(c),"per_million":rate(c,obs),"distinct_episodes":len(old)}
    return result


def pilot(baseline):
    rows=sum((read(x) for x in sorted(RUN.glob("pilot_[012].jsonl"))),[])
    jobs=read(RUN/"pilot_jobs.jsonl")
    assert len(rows)==len(jobs)==96 and {r["key"] for r in rows}=={r["key"] for r in jobs}
    p={}
    families=sorted({r["policy"] for r in rows})
    for family in [*families,"new_all"]:
        group=[r for r in rows if (r["policy"]!="reference" if family=="new_all" else r["policy"]==family)]
        c=counts(group); n=sum(r["steps"]+1 for r in group)
        p[family]={"games":len(group),"seeds":len({r["seed"] for r in group}),"ended":sum(r["ended"] for r in group),
                   "observations":n,"events":dict(c),"per_million":rate(c,n),
                   "old_fold":{k:c[k]*1e6/n/baseline[k] for k in DISPLAY if baseline.get(k,0)}}
    candidates=[x for x in families if x!="reference"]
    # Optimistic full-game-only envelope for the *existing tested* three pilots. Every
    # event rate in a fixed-budget concatenation is linear in observation weights.
    matrix=np.array([[p[x]["per_million"].get(k,0.)/baseline[k] for x in candidates] for k in ENDPOINTS])
    opt=linprog([0.]*len(candidates)+[-1.],A_ub=np.column_stack((-matrix,np.ones(len(ENDPOINTS)))),
                b_ub=np.zeros(len(ENDPOINTS)),A_eq=[[*([1.]*len(candidates)),0.]],b_eq=[1.],
                bounds=[(0.,1.)]*len(candidates)+[(0.,None)],method="highs")
    assert opt.success
    envelope={"objective_events":ENDPOINTS,"min_fold_upper_bound_on_pilot_means":float(opt.x[-1]),
              "frame_weights":dict(zip(candidates,opt.x[:-1].tolist())),
              "folds":dict(zip(ENDPOINTS,(matrix@opt.x[:-1]).tolist()))}
    return p,envelope


def main():
    hist=historical(); p,envelope=pilot(hist["v2"]["per_million"])
    craft=json.loads((HERE/"craftax_coverage.json").read_text())
    o=craft["optimizer_transitions"]+craft["episodes"]
    for x in craft["events"].values():
        x["unique_per_million_observations"]=x["unique_transitions"]*1e6/o
        x["actual_per_million_training_frames"]=x["actual_target_visits"]*1e6/craft["budget"]
    reports={**hist,**p}
    report={"history":hist,"pilot":p,"pilot_full_game_envelope":envelope,"craftax":craft}
    (HERE/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    with (HERE/"pilot_vs_history.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(("cohort","observations","event","exact_count","per_million","fold_vs_v2_actual_rate"))
        for name,g in reports.items():
            for k in DISPLAY:
                ref=hist["v2"]["per_million"].get(k,0)
                own=g["per_million"].get(k,0)
                w.writerow((name,g["observations"],k,g["events"].get(k,0),own,own/ref if ref else ""))
    print({p:(r["observations"],[round(r["per_million"].get(k,0)) for k in ENDPOINTS]) for p,r in reports.items()},flush=True)
    print(envelope,flush=True)


if __name__=="__main__":
    main()
