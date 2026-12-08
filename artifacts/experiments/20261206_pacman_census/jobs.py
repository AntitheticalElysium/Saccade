"""Export the exact, compact trainer streams for engine replay."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from saccade import data as D

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"
NATIVE="artifacts/pacman_v2"
FORKS="artifacts/experiments/20261205_pacman_v3_data/run/train_store"


def episodes(store,fraction):
    return D.load_split({"data":{"corpus":store,"monitor_fraction":fraction}})


def clock(obs):
    return dict(score=np.r_[0,obs["rewards"].numpy().astype(int).cumsum()].tolist(),
                lives=obs["lives"].tolist(),level=obs["level"].tolist(),phase=obs["game_state"].tolist())


def write(name,rows):
    rows.sort(key=lambda x:len(x["actions"]),reverse=True)
    (RUN/f"{name}.jsonl").write_text("".join(json.dumps(x,separators=(",",":"))+"\n" for x in rows))


def main():
    groups=episodes(NATIVE,.05)
    native={}
    for split,eps in groups.items():
        for e in eps:
            obs=D.episode_fields(e)
            native[e.key]=dict(key=e.key,split=split,job=obs["job"],actions=obs["actions_taken"].tolist(),
                               term=bool(obs["terminated"][-1]),truncate=bool(obs["truncated"][-1]),**clock(obs))
    write("native",list(native.values()))
    roots={}
    for e in episodes(FORKS,0)["train"]:
        x=D.episode_fields(e)
        key,t=x["source_episode"],x["source_first_fork_frame"]
        source=native[key]
        assert source["split"] in ("train","monitor")
        prefix=x["prefix_observations"]
        assert prefix==48 and len(x["actions_taken"])-prefix+1==16
        c=clock(x)
        suffix={k:v[prefix:] for k,v in c.items()}
        suffix["score"]=[v+c0 for v,c0 in zip(suffix["score"],[source["score"][t-1]-c["score"][prefix-1]]*16)]
        suffix.update(actions=x["actions_taken"][prefix-1:].tolist(), key=e.key,arm=x["branch"])
        prefix_row=roots.setdefault((key,t),dict(key=key,split="branch",job=source["job"],
            actions=source["actions"][:t-1],score=source["score"][t-1],phase=source["phase"][t-1],
            lives=source["lives"][t-1],level=source["level"][t-1],fork=t,arms=[]))
        prefix_row["arms"].append(suffix)
    write("branches",list(roots.values()))
    print({k:len(v) for k,v in groups.items()},len(roots),sum(len(x["arms"]) for x in roots.values()),flush=True)


if __name__=="__main__":
    main()
