"""Reproduce the exact v2/v3 training stream cursors without decoding observations."""
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T

HERE=Path(__file__).resolve().parent
CENSUS=HERE.parent/"20261206_pacman_census"/"run"
BASE={"v2":HERE.parent/"20261204_ap1_pacman_v2/run/world","v3":HERE.parent/"20261206_ap1_pacman_v3/run/world"}
NR=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v3.noisy_record")


def lines(p):
    return [json.loads(z) for z in p.read_text().splitlines()]


def stream(ck,episodes):
    cfg=ck["cfg"]
    d,P=cfg["data"],cfg["data"]["context_prefix"]
    s=D.Streams(episodes,d["streams"],P,ck["world_seed"])
    full=Counter()
    total=0
    for _ in range(ck["state"]["update"]):
        steps=d["chunk_steps"][total>=cfg["p1"]["frames"]/2]
        for lane in range(len(s.cur)):
            pending=steps
            while pending:
                e,uid=s.cur[lane]; t=s.t[lane]
                span=min(pending,episodes[e].T+1-t)
                end=t+span
                looks=D.fixation_prior(s.rng,(span,))
                tail=max(0,span-P)
                emitted=[(e,uid,t+j,int(q[0]),int(q[1])) for j,q in enumerate(looks) if j>=tail]
                s.hist[lane]=(s.hist[lane]+emitted)[-P:]
                s.t[lane]=end
                pending-=span
                if end==episodes[e].T+1:
                    full[e]+=1
                    s.cur[lane],s.t[lane]=s._pull(),0
            total+=steps
    assert total==ck["state"]["frames"]
    assert s.state()==ck["streams"]
    return full,[(e,t) for (e,_),t in zip(s.cur,s.t) if t>0]


def compile_native():
    orig={x["key"]:x for i in range(3) for x in lines(CENSUS/f"native_motion_{i}.jsonl")}
    prefixes={(x["key"],x["fork"]):x for i in range(3) for x in lines(CENSUS/f"prefix_{i}.jsonl")}
    b={(x["key"],x["fork"]):x for i in range(3) for x in lines(CENSUS/f"branches_{i}.jsonl")}
    by_branch={a["key"]:(prefixes[k],a) for k,r in b.items() for a in r["arms"]}
    specs={v["key"]:v for v in lines(CENSUS/"native.jsonl")}
    return orig,by_branch,specs


def main():
    native,branches,specs=compile_native()
    total={}
    unfinished=[]
    for model,root in BASE.items():
        ck=torch.load(root/"ckpt_10.pt",map_location="cpu",mmap=True,weights_only=False)
        cfg=ck["cfg"]
        eps=(D.load_split if model=="v2" else NR.load_split)(cfg)["train"]
        full,partial=stream(ck,eps)
        counts=Counter()
        source=Counter()
        phase=Counter()
        ids=set();roots=set()
        for e,n in full.items():
            ep=eps[e]
            ids.add(ep.key)
            ex=ep.T+1
            source["all"]+=ex*n
            if ep.key in branches:
                r,b=branches[ep.key]
                roots.add((r["key"],r["fork"]))
                source["branch_prefix"]+=48*n; source["branch_suffix"]+=(ex-48)*n
                for k,v in (Counter(r["c"])+Counter(b["c"])).items():
                    if not k.startswith(("J:","T:")): counts[k]+=v*n
            else:
                source["native"]+=ex*n
                for k,v in native[ep.key]["c"].items():
                    if not k.startswith(("J:","T:")): counts[k]+=v*n
        for j,(e,n) in enumerate(partial):
            ep=eps[e]
            obs=D.episode_fields(ep)
            source["all"]+=n
            ids.add(ep.key)
            if ep.key in branches:
                r,_=branches[ep.key]
                roots.add((r["key"],r["fork"]))
                source["branch_prefix"]+=min(48,n); source["branch_suffix"]+=max(0,n-48)
                meta=specs[obs["source_episode"]]
                origin=obs["source_first_fork_frame"]-48
            else:
                source["native"]+=n
                meta=specs[ep.key]; origin=0
            unfinished.append(dict(key=f"{model}-{j}-{ep.key}",model=model,job=meta["job"],before=meta["actions"][:origin],
                      actions=obs["actions_taken"][:n-1].tolist(),
                      score=(meta["score"][origin]+np.r_[0,obs["rewards"][:n-1].numpy().astype(int).cumsum()]).tolist(),
                      lives=obs["lives"][:n].tolist(),level=obs["level"][:n].tolist(),phase=obs["game_state"][:n].tolist()))
        expected=ck["state"]["frames"]
        assert source["all"]==expected and sum(source[k] for k in ("native","branch_prefix","branch_suffix"))==expected
        total[model]={"verified_final_stream_state":True,"source":source,"unique_seen_episodes":len(ids),
                    "unique_seen_branch_roots":len(roots),"full_episodes":sum(full.values()),"partial_episodes":len(partial),
                    "complete_episode_counts":counts}
        print(model,dict(source),"complete",sum(full.values()),"partial",len(partial),flush=True)
    (HERE/"stream_counts.json").write_text(json.dumps(total,indent=2)+"\n")
    (HERE/"partial_windows.json").write_text(json.dumps(unfinished,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
