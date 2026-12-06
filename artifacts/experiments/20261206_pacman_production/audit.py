"""Exact loader exposure, held-out ancestry and deduplicated factual coverage."""
from collections import Counter, defaultdict
import argparse
from hashlib import file_digest
import json
import math
from unittest.mock import patch

import numpy as np

from saccade import data as D
from .common import COUNT_KEYS, RUN, SUSTAINED, Catalog, rates, records


def unique_factual(rows,catalog):
    spans=defaultdict(list)
    alt=Counter()
    sustained=defaultdict(set)
    for row in rows:
        local=0
        for v in row["views"]:
            if v["asset"].startswith("alt-"):
                n=v["end"]-v["begin"]
                for k,ts in row["events"].items():alt[k]+=int(sum(local<=i<local+n for i in ts))
            else:
                spans[v["asset"]].append((v["begin"],v["end"]))
                for name in SUSTAINED:
                    sustained[name].update((v["asset"],v["begin"]+i-local) for i in row["events"].get(name,[])
                                           if local<=i<local+v["end"]-v["begin"])
            local+=v["end"]-v["begin"]
    factual=Counter()
    distinct=0
    for k,windows in spans.items():
        intervals=[]
        for a,b in sorted(windows):
            if intervals and a<intervals[-1][1]:
                intervals[-1]=(intervals[-1][0], max(b,intervals[-1][1]))
            else: intervals.append((a,b))
        distinct+=sum(b-a for a,b in intervals)
        source=catalog.get(k)
        for name,values in source["events"].items():
            if name not in COUNT_KEYS or name in SUSTAINED:continue
            for a,b in intervals:
                l,r=np.searchsorted(values,[a+1,b])
                factual[name]+=int(r-l)
    factual.update({name:len(anchors) for name,anchors in sustained.items()})
    return dict(parent_sources=len(spans),unique_factual_observations=distinct,
                factual_events=dict(factual),alternate_events=dict(alt))


def stream_exposures(rows,budget,seed):
    sizes=np.array([len(x["score"]) for x in rows])
    episodes=[D.Episode(0,i,int(n-1),r["key"],"") for i,(r,n) in enumerate(zip(rows,sizes))]
    streams=D.Streams(episodes,16,8,seed)
    # Cross-check the batched RNG advancement across real episode boundaries.
    native=D.Streams(episodes,16,8,seed)
    finished=Counter()
    observations=0
    while observations<budget:
        chunk=64 if observations<budget/2 else 256
        for lane in range(16):
            left=chunk
            while left:
                (e,uid),t=streams.cur[lane],streams.t[lane]
                span=min(left,int(sizes[e])-t)
                D.fixation_prior(streams.rng,(span,))
                left-=span
                t+=span
                if t==sizes[e]:
                    finished[e]+=1;streams.cur[lane],streams.t[lane]=streams._pull(),0
                else:streams.t[lane]=t
        observations+=16*chunk
        if observations<=8192:
            with patch.object(D,"gather",return_value=None):native.next(chunk)
            assert (streams.cur,streams.t,streams.queue,streams.uid,streams.rng.bit_generator.state)==(
                native.cur,native.t,native.queue,native.uid,native.rng.bit_generator.state)
    c=Counter()
    kinds=Counter()
    for e,n in finished.items():
        r=rows[e];kinds[r["stratum"]]+=int(sizes[e])*n
        c.update({k:len(v)*n for k,v in r["events"].items()})
    for lane in range(16):
        e=streams.cur[lane][0];end=streams.t[lane]
        if end:
            r=rows[e];kinds[r["stratum"]]+=end
            for k,v in r["events"].items(): c[k]+=sum(i<end for i in v)
    assert sum(kinds.values())==observations
    return {"observations":observations,"events":dict(c),"stratum_observations":dict(kinds),
            "rates_per_million":{k:c[k]*1e6/observations for k in COUNT_KEYS},"seed":seed}


def audit(rows,catalog,seed,scale=1.):
    train=[r for r in rows if r["split"]=="train"]
    assert len(train)>0
    splits=defaultdict(set)
    for r in rows:splits[r["split"]].add(r["seed"])
    all_names=list(splits)
    assert all(splits[k].isdisjoint(splits[h]) for i,k in enumerate(all_names) for h in all_names[i+1:])
    obs=sum(len(r["score"]) for r in train)
    gs=sum(len(r["score"]) for r in train if r["stratum"]=="complete")
    events=sum((Counter({k:len(v) for k,v in r["events"].items()}) for r in train),Counter())
    roots={r["root"]["key"]:r["root"] for r in train if r.get("root")}
    unique=unique_factual(train,catalog)
    commands=sum((Counter(r["actions"]) for r in train),Counter())
    phases=sum((Counter(r["phase"]) for r in train),Counter())
    rewards=sum((Counter(np.diff(r["score"]).tolist()) for r in train),Counter())
    parent_strata=defaultdict(set)
    for r in train:parent_strata[r["stratum"]].add(r["seed"])
    issue={}
    floor,idle=rates()
    def check(l,n,target):
        if n+1e-8<target:issue[l]=[n,target]
    check("TRAIN observations",obs,math.ceil(2_000_000*scale))
    check("complete fresh observations",gs,math.ceil(1_064_280*scale))
    check("complete frame share",gs/obs,.45)
    check("verified matched roots",len(roots),math.ceil(12_000*scale))
    check("strict matched roots",sum(v["strict"] for v in roots.values()),math.ceil(4_000*scale))
    check("fork parents",len({v["seed"] for v in roots.values()}),math.ceil(1000*scale))
    check("fork geometries",len({tuple(v["geometry"]) for v in roots.values()}),math.ceil(160*scale))
    check("bell captures",unique["factual_events"].get("fruit_eaten_bell",0)+unique["alternate_events"].get("fruit_eaten_bell",0),math.ceil(100*scale))
    check("key captures",unique["factual_events"].get("fruit_eaten_key",0)+unique["alternate_events"].get("fruit_eaten_key",0),math.ceil(100*scale))
    for rare in ("fruit_eaten_bell","fruit_eaten_key"):
        check(rare+" in independently seeded complete games",
              len({r["seed"] for r in train if r["stratum"]=="complete" and r["events"].get(rare)}),math.ceil(80*scale))
    check("unique fourth-capture",unique["factual_events"].get("ghost_chain_1600",0)+unique["alternate_events"].get("ghost_chain_1600",0),math.ceil(25*scale))
    values=stream_exposures(train,round(12_800_000*scale),seed)
    for k,r in floor.items():
        check("actual emitted "+k,values["rates_per_million"][k],1e6*r)
        check("physical corpus "+k,1e6*events[k]/obs,1e6*r)
    if events["stationary_active"]>idle*obs:issue["stationary rate"]=[events["stationary_active"]/obs,idle]
    if values["rates_per_million"]["stationary_active"]>idle*1e6:
        issue["actual stationary rate"]=[values["rates_per_million"]["stationary_active"],idle*1e6]
    return {"train_observations":obs,"complete_observations":gs,"train_episodes":len(train),
            "independent_parent_counts":{k:len(v) for k,v in splits.items()},
            "verified_matched_roots":len(roots),"strict_roots":sum(r["strict"] for r in roots.values()),
            "matched_parent_seeds":len({r["seed"] for r in roots.values()}),
            "matched_geometries":len({tuple(r["geometry"]) for r in roots.values()}),
            "stratum_independent_parents":{k:len(v) for k,v in sorted(parent_strata.items())},
            "physical_commands":{k:commands[i] for i,k in enumerate(("none","up","left","down","right"))},
            "physical_phase_observations":dict(sorted(phases.items())),
            "physical_reward_transitions":dict(sorted(rewards.items())),
            "physical_event_counts":dict(events),"unique_factual_and_alternate":unique,
            "actual_optimizer_exposures":values,"issues":issue,"pass":not issue}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("waves",nargs="+")
    ap.add_argument("--episodes",nargs="+",required=True)
    ap.add_argument("--seed",type=int,default=1)
    ap.add_argument("--scale",type=float,default=1.)
    ap.add_argument("--name",default="training")
    a=ap.parse_args()
    sources=Catalog(a.waves)
    inputs=[RUN/(part+"_episodes.jsonl") for part in a.episodes]
    rows=[x for part in inputs for x in records(part)]
    result=audit(rows,sources,a.seed,a.scale)
    result["validation_scale"]=a.scale
    result["episode_sha256"]={}
    for part in inputs:
        with part.open("rb") as stream:result["episode_sha256"][part.name]=file_digest(stream,"sha256").hexdigest()
    (RUN/(a.name+"_audit.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("train_observations","verified_matched_roots","issues","pass")},indent=2))
