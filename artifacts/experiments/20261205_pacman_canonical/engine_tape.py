"""Prepare and validate exact engine branches with only archived real inputs."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from saccade import data as D

OUT=Path(__file__).resolve().parent/"run"
H=10
CFG={"data":{"corpus":"artifacts/pacman_v2","monitor_fraction":.05}}


def prepare():
    eps=D.load_split(CFG)["final"]
    rng=np.random.default_rng(122803)
    all_sites=[]
    with np.load(OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as p:
        offsets=np.r_[0,np.cumsum(p["lengths"])]
        keys={str(k):i for i,k in enumerate(p["keys"])}
        positions=p["pos"]
    for j in rng.permutation(len(eps)):
        ep=eps[j]
        fields=D.episode_fields(ep)
        source=fields["game_state"].numpy()
        actions=fields["actions_taken"].numpy()
        offset=offsets[keys[ep.key]]
        pos=positions[offset:offset+len(source)]
        scores=np.r_[0,np.cumsum(fields["rewards"].numpy())]
        candidates=np.arange(96,min(ep.T-H-2,460))
        clean=(source[candidates[:,None]+np.arange(-1,H)]==0).all(1)
        visible=np.isfinite(pos[candidates[:,None]+np.arange(-1,H)]).all((1,2))
        candidates=candidates[clean&visible]
        if len(candidates)==0:
            continue
        for frame in rng.choice(candidates,size=min(2,len(candidates)),replace=False):
            first=frame-1
            all_sites.append(dict(key=ep.key,index=int(j),frame=int(frame),job=fields["job"],prefix=actions[:first].tolist(),
                                  actions={"recorded":actions[first:first+H].tolist(),**{str(k):[k]*H for k in range(5)}},
                                  observed=dict(position=pos[first:first+H+1].tolist(),score=scores[first:first+H+1].tolist(),
                                                lives=fields["lives"][first:first+H+1].tolist(),
                                                level=fields["level"][first:first+H+1].tolist(),
                                                code=source[first:first+H+1].tolist())))
        if len(all_sites)>=96:
            break
    OUT.mkdir(exist_ok=True)
    (OUT/"branch_input.json").write_text(json.dumps(all_sites)+"\n")
    print("engine branch sites",len(all_sites))


def distance(a,b):
    q=np.asarray(a)-np.asarray(b)
    q[...,0]=(q[...,0]+112)%224-112
    return np.linalg.norm(q,axis=-1)


def check():
    rows=json.loads((OUT/"branch_input.json").read_text())
    done=[json.loads(z) for z in (OUT/"engine_branches.jsonl").read_text().splitlines()]
    assert len(rows)==len(done)
    panel=[]
    errors=[]
    exact={k:0 for k in ("score","lives","level","code")}
    for row,one in zip(rows,done):
        assert (row["key"],row["frame"])==(one["key"],one["frame"])
        v=one["values"]
        obs=np.array([v["recorded"]["anchor"],*v["recorded"]["states"]])
        assert all(v[k]["anchor"]==v["recorded"]["anchor"] for k in v)
        g=distance(obs[:,:2],row["observed"]["position"])
        errors.extend(g.tolist())
        for i,k in enumerate(exact,2):
            exact[k]+=int(np.sum(obs[:,i]!=row["observed"][k]))
        if np.max(g)>3 or np.any(obs[:,3:]!=np.array([row["observed"][k] for k in ("lives","level","code")]).T):
            continue
        positions={k:np.array(v[k]["states"]) for k in map(str,range(5))}
        options=[]
        for k in ("1","2","3","4"):
            if (positions[k][:5,5]==0).all() and (positions["0"][:5,5]==0).all():
                separation=float(distance(positions[k][4,:2],positions["0"][4,:2]))
                if separation>=16:
                    options.append((k,separation))
        if options:
            panel.append(dict(key=row["key"],index=row["index"],frame=row["frame"],options=options,
                              real={k:v.tolist() for k,v in positions.items()}))
    summary=dict(sites=len(rows),mismatches=exact,position_error=np.quantile(errors,[.5,.9,.99,1.]).tolist(),
                 held_starts=len(panel),effective_keys=sum(len(x["options"]) for x in panel))
    (OUT/"engine_report.json").write_text(json.dumps(summary,indent=2)+"\n")
    (OUT/"held_panel.json").write_text(json.dumps(panel)+"\n")
    print(summary)


def capture_tape():
    rows={(q["key"],q["frame"]):q for q in json.loads((OUT/"branch_input.json").read_text())}
    panel={}
    for q in json.loads((OUT/"held_panel.json").read_text()):
        panel.setdefault(q["key"],q)
    selected=[]
    for q in panel.values():
        key=max(q["options"],key=lambda z:z[1])[0]
        row=rows[q["key"],q["frame"]].copy()
        row["actions"]={k:row["actions"][k] for k in ("0",key)}
        selected.append(row)
    (OUT/"capture_input.json").write_text(json.dumps(selected)+"\n")
    print(len(selected),"first-branch episodes captured")


if __name__=="__main__":
    {"check":check,"capture":capture_tape}.get(sys.argv[1] if len(sys.argv)>1 else "",prepare)()
