"""Prepare matched training alternatives from real replay prefixes only."""
import json
import sys

import numpy as np

from .engine_tape import CFG, D, OUT, distance


def main():
    train=D.load_split(CFG)["train"]
    rng=np.random.default_rng(122890)
    jobs=[]
    for i in rng.permutation(len(train)):
        ep=train[i]
        obs=D.episode_fields(ep)
        play=obs["game_state"].numpy()
        action=obs["actions_taken"].numpy()
        rows=np.arange(80,min(len(action)-12,500))
        if not len(rows):
            continue
        healthy=(play[rows[:,None]+np.arange(-8,10)]==0).all(1)
        change=action[rows-1]!=action[rows-2]
        pool=rows[healthy&change] if len(jobs)%2==0 else rows[healthy]
        if not len(pool):
            continue
        t=int(rng.choice(pool))
        jobs.append(dict(key=ep.key,index=int(i),frame=t,job=obs["job"],prefix=action[:t-1].tolist(),
                         actions={str(k):[k]*10 for k in range(5)}))
        if len(jobs)==128:
            break
    assert len(jobs)==128
    (OUT/"train_forks_input.json").write_text(json.dumps(jobs)+"\n")
    print("training-only fork starts",len(jobs))


def report():
    tape=json.loads((OUT/"train_forks_input.json").read_text())
    branches=[json.loads(x) for x in (OUT/"train_forks_engine.jsonl").read_text().splitlines()]
    assert len(tape)==len(branches)==128
    eps=D.load_split(CFG)["train"]
    counts=[]
    per_action=np.zeros(5,dtype=int)
    for row,branch in zip(tape,branches):
        ep=eps[row["index"]]
        obs=D.episode_fields(ep)
        t=row["frame"]-1
        assert row["key"]==ep.key==branch["key"] and row["frame"]==branch["frame"]
        real=[int(obs["rewards"][:t].sum()),int(obs["lives"][t]),int(obs["level"][t]),int(obs["game_state"][t])]
        values=branch["values"]
        assert all(x["anchor"][2:]==real for x in values.values())
        end=np.asarray([values[str(k)]["states"][4] for k in range(5)])
        near_actual=distance(end[:,:2],end[int(obs["actions_taken"][t]),:2])
        usable=(near_actual>=16)&(end[:,5]==0)
        counts.append(int(usable.sum()))
        per_action+=usable
    data=dict(starts=len(counts),at_least_one=int((np.asarray(counts)>0).sum()),
              alternative_trajectories=int(sum(counts)),by_key=per_action.tolist())
    (OUT/"train_forks_report.json").write_text(json.dumps(data,indent=2)+"\n")
    print(data)


def capture_tape():
    jobs=json.loads((OUT/"train_forks_input.json").read_text())
    branches=[json.loads(x) for x in (OUT/"train_forks_engine.jsonl").read_text().splitlines()]
    eps=D.load_split(CFG)["train"]
    with np.load(OUT.parents[1]/"20261204_pacman_corpus_v2/run/positions_v2.npz") as p:
        offsets=np.r_[0,np.cumsum(p["lengths"])]
        index={str(k):i for i,k in enumerate(p["keys"])}
        positions=p["pos"]
    selected=[]
    for job,branch in zip(jobs,branches):
        assert job["key"]==branch["key"] and job["frame"]==branch["frame"]
        source=D.episode_fields(eps[job["index"]])
        t=job["frame"]-1
        target=positions[offsets[index[job["key"]]]+t+5]
        candidates=[]
        for k in map(str,range(1,5)):
            rollout=np.asarray(branch["values"][k]["states"])
            if (rollout[:,5]==0).all():
                error=float(distance(rollout[4,:2],target))
                if error>=16:
                    candidates.append((error,k))
        if candidates:
            _,k=max(candidates)
            chosen={**job,"actions":{"recorded":source["actions_taken"][t:t+10].tolist(),k:[int(k)]*10}}
            selected.append(chosen)
    (OUT/"train_capture_input.json").write_text(json.dumps(selected)+"\n")
    print("matched TRAIN viewport pairs",len(selected))


if __name__=="__main__":
    {"report":report,"capture":capture_tape}.get(sys.argv[1] if len(sys.argv)>1 else "",main)()
