"""Select new trajectories against explicit coverage constraints before rendering."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import argparse
import json
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .common import (Catalog, RUN, COUNT_KEYS, REVERSE, SUSTAINED, TURN, aggregate, counts_sum,
                     rates, records, release_events, role, window)

KIDX={k:i for i,k in enumerate(COUNT_KEYS)}
RARE={"fruit_eaten_bell":100,"fruit_eaten_key":100,"ghost_chain_1600":25}
EVENT_KEYS=("maze_clear","game_over","ready_onset","ready_restart","fruit_timeout","extra_life","ghost_chain_1600",
            "fruit_eaten_key","fruit_eaten_bell","ghost_eaten","energizer_eaten","player_tunnel_wrap","fruit_eaten")
LIFECYCLE={"maze_clear","ready_restart","game_over"}


@dataclass
class Packet:
    kind:str
    profile:str
    refs:list
    observations:int
    v:np.ndarray
    root:dict|None=None

    @property
    def quality(self):
        return float((self.v[KIDX[TURN]]+0.4*self.v[KIDX[REVERSE]])/self.observations)


def packet(kind,profile,items,event_counts,n,root=None):
    return Packet(kind,profile,items,n,np.array([event_counts.get(k,0) for k in COUNT_KEYS],dtype=float),root)


def natural(k,lo,hi):
    return dict(source=k,begin=int(lo),end=int(hi))


def telemetry(catalog,validate=False):
    full=[];dense=[];by_event={}
    for key in sorted(catalog.source):
        r=catalog.get(key)
        if validate:
            assert len(r["stream"])==r["steps"]+1
            for k in COUNT_KEYS:
                assert r["c"].get(k,0)==len(r["events"].get(k,[])),(key,k)
        tag=role(r)
        size=r["steps"]+1
        if tag=="complete" and r["ended"]:
            full.append(packet("complete",r["profile"],[natural(key,0,size)],aggregate(r),size))
        if tag=="dense":
            tc,rv,active,still=(np.asarray(r["events"].get(k,[]),dtype=int)
                                 for k in (TURN,REVERSE,"active","stationary_active"))
            options=[]
            for width in (28,40,56,80,104):
                a=np.arange(26,size-width+1,6); b=a+width
                def num(seq):return np.searchsorted(seq,b)-np.searchsorted(seq,a+1)
                t,v,h,s=num(tc),num(rv),num(active),num(still)
                use=(t>=2)&(h>=width*.72)&(s<=width*.15)
                positions=np.flatnonzero(use)
                for i in positions:
                    score=(4*t[i]+1.3*v[i])/width-.003*s[i]
                    options.append((score,int(a[i]),int(b[i])))
            used=[]
            for _,a,b in sorted(options,reverse=True):
                if any(y+6>a and x-6<b for x,y in used):continue
                used.append((a,b))
                dense.append(packet("dense",r["profile"],[natural(key,a,b)],window(r,a,b),b-a))
                if len(used)==12:break
        if tag=="event":
            by_event[key]=r
    return full,dense,by_event


def capsules(parents):
    selected=[]
    occupied=defaultdict(list)
    rows=list(parents.values())
    stream={r["key"]:np.asarray(r["stream"],dtype=np.int32) for r in rows}
    groups=defaultdict(list)
    for r in rows: groups[r["profile"]].append(r)
    rng=np.random.default_rng(24066)
    def free(k,a,b):
        return all(y<=a or x>=b for x,y in occupied[k])
    def is_free_batch(k,a,b):
        free_mask=np.ones(len(a),dtype=bool)
        for x,y in occupied[k]:free_mask&=(b<=x)|(a>=y)
        return free_mask
    for mechanic in EVENT_KEYS:
        trigger="ready_restart" if mechanic=="ready_onset" else mechanic
        possible=[]
        for r in rows:
            k=r["key"]; y=stream[k]
            if mechanic in ("ready_onset","ready_restart"):
                short=(r["seed"]//2)%2==0
                if short!=(mechanic=="ready_onset"):continue
            for t in r["events"].get(trigger,[]):
                a=t-int(rng.integers(21,41))
                b=t+int(rng.integers(19,39))
                if mechanic=="game_over":
                    b=t+1
                elif mechanic=="ready_onset":
                    # Keep dying and the actual READY onset. Full-voyage restart
                    # windows and complete games retain the timer and return to play.
                    a=t-int(rng.integers(14,20)); b=t+int(rng.integers(16,23))
                elif mechanic in LIFECYCLE:
                    ready=np.flatnonzero(y[t:,4]==0)
                    if len(ready)==0:continue
                    b=t+int(ready[0])+17
                    if mechanic=="ready_restart":
                        deceased=np.flatnonzero(y[:t,4]==0)
                        if len(deceased)==0:continue
                        a=min(a,int(deceased[-1])-20)
                if a<1 or b>len(y) or b-a<28 or b-a>220:continue
                possible.append((k,t,a,b))
        # Shorter valid spans are denser. Jitter prevents a common pivot offset.
        possible.sort(key=lambda d:d[3]-d[2]+float(rng.uniform(0,20)))
        n=0
        for k,t,a,b in possible:
            if not free(k,a,b):continue
            r=parents[k]; y=stream[k]; length=b-a
            alternatives=groups[r["profile"]]
            if len(alternatives)>60:alternatives=[alternatives[i] for i in rng.choice(len(alternatives),60,replace=False)]
            best=None
            for other in alternatives:
                l=other["key"]
                if l==k:continue
                z=stream[l]
                a0=np.arange(26,len(z)-length+1,13)
                if not len(a0):continue
                b0=a0+length
                times=other["events"].get(trigger,[])
                empty=np.searchsorted(times,b0)==np.searchsorted(times,a0+1)
                valid=empty&(z[a0,4]==y[a,4])&is_free_batch(l,a0,b0)
                score=100*np.abs(z[a0,3]-y[a,3])+np.abs(a0-a)
                score[~valid]=np.iinfo(score.dtype).max
                ix=int(np.argmin(score))
                if valid[ix] and (best is None or score[ix]<best[0]):
                    best=(int(score[ix]),l,int(a0[ix]),int(b0[ix]))
            if best is None:continue
            _,l,c,d=best
            occupied[k].append((a,b));occupied[l].append((c,d))
            refs=[{**natural(k,a,b),"control":False},{**natural(l,c,d),"control":True}]
            cts=counts_sum((window(r,a,b),window(parents[l],c,d)))
            selected.append(packet("support_"+mechanic,r["profile"],refs,event_counts=cts,n=2*length))
            n+=1
        print("candidate lifecycle packets",mechanic,n,flush=True)
    return selected


def forks(catalog,files,compact=False):
    selected=[]; used=defaultdict(list)
    cached_key=None
    source=None
    for f in files:
        for r in records(f):
            if not r["accepted"]:continue
            k,t,w=r["parent"],r["t"],r["warm"]
            alternate=r["alternate"]
            if compact and r["seed"]%10<7 and r["split"]=="train":
                # Keep a dozen factual observations plus eight real outcomes in
                # most steering pairs, and preserve the longer witness cohort.
                w=min(w,12)
                alternate=alternate[:8]
            size=len(alternate)
            a,b=t-w,t+size
            # Candidate generators enforce scarcity by family; this prevents near-identical pivots.
            if any(abs(t-u)<7 for u in used[k]): continue
            used[k].append(t)
            if k!=cached_key:
                source=catalog.get(k)
                cached_key=k
            alt_events={c:[i for i in times if i<=size] for c,times in r["events"].items() if c in COUNT_KEYS}
            action_trace=[source["stream"][t-1],*alternate]
            alt_events.update(release_events(action_trace,initial=False))
            varied=release_events([*source["stream"][a:t],*alternate])
            for name in SUSTAINED:
                alt_events[name]=[i-w+1 for i in varied[name] if i>=w]
            alt={c:len(times) for c,times in alt_events.items()}
            c=counts_sum((window(source,a,b),window(source,a,t),alt))
            refs=[natural(k,a,b),dict(source=k,begin=a,end=b,anchor=t,alternate=alternate,
                                     alternate_events=alt_events,identity=r["key"])]
            selected.append(packet("fork",r["profile"],refs,c,2*(w+size),
                 {u:r[u] for u in ("key","parent","seed","t","strict","geometry","separation","split")}))
    return selected


def choose(pool,scale,extra_margin):
    obs=np.array([x.observations for x in pool],dtype=float)
    complete=np.array([x.kind=="complete" for x in pool],dtype=float)
    branch=np.array([x.kind=="fork" for x in pool],dtype=float)
    strict=np.array([x.root is not None and x.root["strict"] for x in pool],dtype=float)
    count=np.stack([x.v for x in pool]).T
    by_seed={x.root["seed"] for x in pool if x.root}
    by_geo={tuple(x.root["geometry"]) for x in pool if x.root}
    obligations={}
    def lower(key,vector,floor):obligations[key]=(np.asarray(vector,dtype=float),float(floor))
    def actual_goal(n):return math.ceil(scale*n)
    lower("at_least_two_million",obs,actual_goal(2_000_000))
    lower("complete_observations",obs*complete,actual_goal(1_064_280))
    lower("complete_share",obs*(complete-.45),0)
    lower("fork_roots",branch,actual_goal(12000))
    lower("strict_roots",strict,actual_goal(4000))
    for p in ("maneuver","progress","danger","hunt","latefruit"):
        lower("complete_policy_"+p,obs*np.array([x.kind=="complete" and x.profile==p for x in pool]),actual_goal(30_000))
    minimum,maximum=rates()
    for k,r in minimum.items():
        lower("rate_"+k,count[KIDX[k]]-(1.008+extra_margin.get(k,0.))*r*obs,0)
    lower("idle_ceiling",maximum*obs-count[KIDX["stationary_active"]],0)
    for k,n in RARE.items(): lower("unique_"+k,count[KIDX[k]],actual_goal(n))
    for k in ("fruit_eaten_bell","fruit_eaten_key"):
        lower("independent_complete_games_"+k,np.array([x.kind=="complete" and x.v[KIDX[k]]>0 for x in pool]),
              actual_goal(80))
    # Pre-buy one verified root in each of the least-redundant requested contexts.
    fixed=set(); prior_geo=set(); prior_seed=set()
    ranked=sorted([(i,x) for i,x in enumerate(pool) if x.root],key=lambda it:(it[1].root["strict"],it[1].quality),
                  reverse=True)
    for i,x in ranked:
        geo=tuple(x.root["geometry"]); seed=x.root["seed"]
        if geo not in prior_geo and len(prior_geo)<actual_goal(160):
            fixed.add(i);prior_geo.add(geo);prior_seed.add(seed)
    for i,x in ranked:
        seed=x.root["seed"]
        if seed not in prior_seed and len(prior_seed)<actual_goal(1000):
            fixed.add(i);prior_seed.add(seed)
    capacity={"packets":len(pool),"total_observations":int(obs.sum()),"fork_roots":int(branch.sum()),
              "strict_roots":int(strict.sum()),"seed_families":len(by_seed),"geometry":len(by_geo),
              "possible_complete_observations":int((obs*complete).sum())}
    if len(prior_seed)<actual_goal(1000) or len(prior_geo)<actual_goal(160):
        return None,{"capacity":capacity,"error":"candidate ancestry/geometry below gate"}
    A=np.stack([-x for x,_ in obligations.values()])
    b=-np.array([r for _,r in obligations.values()])
    lp=linprog(obs,A_ub=A,b_ub=b,bounds=[(1.,1.) if i in fixed else (0.,1.) for i in range(len(pool))],method="highs")
    if not lp.success:
        # Preserve the exact violated gate rather than changing its definition.
        weights=np.maximum(1.,np.abs(b))
        for i,(label,(v,floor)) in enumerate(obligations.items()):
            if label.startswith("rate_"):weights[i]=max(1.,2_000_000*scale*minimum[label[5:]])
        A_diag=np.column_stack((A,-np.diag(weights)))
        recovery=linprog(np.r_[obs*1e-10,np.ones(len(obligations))],A_ub=A_diag,b_ub=b,
                         bounds=[(1.,1.) if i in fixed else (0.,1.) for i in range(len(pool))]+[(0,None)]*len(obligations),
                         method="highs")
        if not recovery.success:return None,{"capacity":capacity,"error":lp.message}
        miss={k:round(float(v),4) for k,v in zip(obligations,recovery.x[len(pool):]) if v>1e-6}
        return None,{"capacity":capacity,"error":lp.message,"normalized_gate_shortfalls":miss}
    rounded=lp.x>1e-7
    if (A@rounded>b+1e-8).any():
        # A fractional episode is unusable. Keep the bulk of the LP solution
        # fixed and find an exact binary repair among near-equivalent packets.
        fractional=(lp.x>1e-7)&(lp.x<1-1e-7)
        alternatives=np.argsort(np.abs(lp.lower.marginals+lp.upper.marginals))
        free=fractional.copy()
        free[alternatives[:1200]]=True
        if fixed:free[list(fixed)]=False
        locked=rounded&~free
        remaining=b-A@locked
        repair=milp(obs[free]/100,integrality=np.ones(int(free.sum())),
                    bounds=Bounds(0,1),constraints=LinearConstraint(A[:,free],-np.inf,remaining),
                    options={"time_limit":60,"mip_rel_gap":.001})
        if repair.x is not None:
            rounded=locked
            rounded[free]=repair.x>.5
        print("integer packing",repair.message,flush=True)
    selected=np.flatnonzero(rounded)
    errors={}
    for k,(a,bound) in obligations.items():
        actual=float(a[selected].sum())
        if actual<bound-1e-8:errors[k]=dict(actual=actual,threshold=bound)
    if errors: return None,{"capacity":capacity,"packing_shortfalls":errors}
    rows=[pool[i] for i in selected]
    return rows,{"capacity":capacity,"selected_packets":len(rows),"minimum_observations":float(lp.fun),
                 "selected_observations":int(obs[selected].sum()),
                 "kind_observations":dict(Counter({k:sum(x.observations for x in rows if x.kind==k)
                                                    for k in sorted({z.kind for z in rows})})),
                 "events":{k:int(count[i,selected].sum()) for i,k in enumerate(COUNT_KEYS)},
                 "rate_vs_gate":{k:float(count[KIDX[k],selected].sum()/obs[selected].sum()/rate0) for k,rate0 in minimum.items()},
                 "fork_parents":len({x.root["seed"] for x in rows if x.root}),
                 "fork_geometry":len({tuple(x.root["geometry"]) for x in rows if x.root}),
                 "fork_count":sum(x.root is not None for x in rows),
                 "strict_count":sum(x.root is not None and x.root["strict"] for x in rows)}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("waves",nargs="+");a.add_argument("--fork-pattern",required=True)
    a.add_argument("--name",default="selected");a.add_argument("--scale",type=float,default=1.)
    a.add_argument("--compact-forks",action="store_true")
    a.add_argument("--extra-margin",action="append",default=[], metavar="EVENT=FRACTION")
    args=a.parse_args()
    assert 0<args.scale<=1
    c=Catalog(args.waves)
    full,dense,by_event=telemetry(c,True)
    f=forks(c,sorted(RUN.glob(args.fork_pattern)),args.compact_forks)
    caps=capsules(by_event)
    pool=[*full,*dense,*f,*caps]
    print("packet candidates",len(full),len(dense),len(f),len(caps),flush=True)
    margin=dict((k,float(v)) for k,v in (entry.split("=",1) for entry in args.extra_margin))
    assert all(k in rates()[0] and v>=0 for k,v in margin.items())
    selected,report=choose(pool,args.scale,margin)
    report.update(scale=args.scale,waves=args.waves,compact_forks=args.compact_forks,extra_margin=margin)
    (RUN/(args.name+"_report.json")).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)
    if selected is None: return
    with (RUN/(args.name+".jsonl")).open("w") as f:
        for item in selected:
            r=dict(kind=item.kind,profile=item.profile,observations=item.observations,refs=item.refs,
                   events={k:int(n) for k,n in zip(COUNT_KEYS,item.v)},root=item.root)
            f.write(json.dumps(r,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
