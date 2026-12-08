"""Choose a bounded paired support pilot from fresh real-game source trajectories."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"
STRATA=("maze_clear","game_over","death_restart","fruit_eaten","ghost_eaten","energizer_eaten")


def records(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def task(row,stream,a,b,label,side,source):
    assert b-a>=32
    return dict(key=f"{label}-{side}-{source['key']}-{a}-{b}",job=row["job"],stratum=label,side=side,
                parent=source["key"],seed=source["seed"],begin=a,end=b,
                before=stream[1:a+1,0].tolist(),actions=stream[a+1:b,0].tolist(),
                score=stream[a:b,1].tolist(),lives=stream[a:b,2].tolist(),
                level=stream[a:b,3].tolist(),phase=stream[a:b,4].tolist())


def main():
    base={r["key"]:r for r in records(RUN/"pilot_jobs.jsonl")}
    detail=[r for f in sorted(RUN.glob("detail_[01].jsonl")) for r in records(f)]
    original={r["key"]:r for f in sorted(RUN.glob("pilot_[012].jsonl")) for r in records(f)}
    assert len(detail)==len(original)==96
    for r in detail:
        assert {k:v for k,v in r.items() if k not in ("stream","markers")}==original[r["key"]]
    trials=[r for r in detail if r["policy"]!="reference"]
    streams={r["key"]:np.array(r["stream"],dtype=np.int32) for r in trials}
    marks={}
    for r in trials:
        y=streams[r["key"]]
        ev=defaultdict(list)
        for i,e in r["markers"]:
            if e=="death":
                if (y[i:,4]==1).any():ev["death_restart"].append(i)
            elif e in STRATA:
                ev[e].append(i)
        over=np.flatnonzero(y[:,4]==4)
        if len(over):ev["game_over"].append(int(over[0]))
        marks[r["key"]]=ev
    used=defaultdict(list)
    gen=np.random.default_rng(22845)
    clips=[]
    def free(k,a,b):
        return all(hi<=a or lo>=b for lo,hi in used[k])
    for label in STRATA:
        hits=[]
        for r in trials:
            y=streams[r["key"]]
            for t in marks[r["key"]][label]:
                a=t-int(gen.integers(28,46))
                b=t+38
                if label in ("game_over","maze_clear","death_restart"):
                    if label=="game_over": b=t+1
                    else:
                        future=np.flatnonzero((y[t:,4]==0))
                        if not len(future): continue
                        b=t+int(future[0])+17
                if a<1 or b>len(y) or b-a<32:continue
                if y[a,4]!=0 and label not in ("game_over","death_restart"):continue
                hits.append((r,t,a,b))
        n=0
        seen=set()
        for ix in gen.permutation(len(hits)):
            r,t,a,b=hits[ix]
            key=r["key"]
            if r["seed"] in seen or not free(key,a,b): continue
            y=streams[key]; length=b-a; candidates=[]
            for q in trials:
                u=q["key"]
                if q["seed"]==r["seed"] or q["policy"]!=r["policy"]:continue
                z=streams[u]
                for c in range(25,max(25,len(z)-length),13):
                    d=c+length
                    if not free(u,c,d) or z[c,4]!=y[a,4] or any(c<=p<d for p in marks[u][label]):
                        continue
                    similarity=250*abs(int(z[c,3])-int(y[a,3]))+abs(c-a)
                    candidates.append((similarity,u,c,d,q))
            if not candidates:continue
            _,u,c,d,q=min(candidates,key=lambda row:row[0])
            clips.extend((task(base[key],y,a,b,label,"event",r),task(base[u],streams[u],c,d,label,"control",q)))
            used[key].append((a,b));used[u].append((c,d))
            seen.add(r["seed"])
            n+=1
            if n==8:break
        print(label,n,"pairs",flush=True)
    forks=[]
    for r in trials:
        key=r["key"]; y=streams[key]
        ok=(y[1:,4]==0)&(y[:-1,4]==0)
        turn=((y[1:,5]-y[:-1,5])%2==1)&(y[1:,0]==y[1:,5])
        cand=np.flatnonzero(ok&turn)+1
        cand=cand[(cand>=64)&(cand<len(y)-25)]
        seen=set()
        for t in gen.permutation(cand):
            geo=(y[t-1,6]//8,y[t-1,7]//8,y[t-1,5],y[t,5])
            if geo in seen:continue
            seen.add(geo)
            forks.append(dict(key=f"{r['key']}-{t}",job=base[key]["job"],parent=key,seed=r["seed"],t=int(t),
                before=y[1:t,0].tolist(),anchor=y[t-1,1:].tolist(),target=y[t,1:].tolist(),
                run=y[t:t+24,0].tolist(),old=int(y[t-1,5]),new=int(y[t,5])))
            if len(seen)==2:break
    (RUN/"clip_jobs.json").write_text(json.dumps(clips,separators=(",",":"))+"\n")
    (RUN/"fork_jobs.jsonl").write_text("".join(json.dumps(k,separators=(",",":"))+"\n" for k in forks))
    print("sample candidate support",len(clips),len(forks),flush=True)


if __name__=="__main__":
    main()
