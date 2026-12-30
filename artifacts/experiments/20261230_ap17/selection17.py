"""Grader-only data. Supply masks to diagnostic replays and dates to read out after the replay."""
from startup import *
from pathlib import Path
from functools import lru_cache
import pairs17
from pairs17 import J as HIST

PANEL=Path.home()/".cache/saccade_runs/20261223_maze_judge/panel/dev.npz"
ELIGIBLE=HIST.ELIGIBLE
TAGS=(1,4,16,64,256,512,"first")
DATES=np.arange(7,1000,8)
EARLY=json.loads((HERE/"intervention.json").read_text())
for p in (Path(pairs17.__file__),Path(HIST.__file__),ELIGIBLE):
    assert EARLY["sources"][p.name]==digest(p)


@lru_cache(maxsize=1)
def panel():
    return dict(np.load(PANEL))


def selected(split):
    look={(ep.shard,ep.slot):ep for ep in split["dev"]}
    group=panel()["mazes"]
    assert len(look)==len(group)==96 and np.array_equal(group,np.load(ELIGIBLE)["groups"])
    assert set(look)==set(map(tuple,group))
    return [look[g,j] for g,j in group]


def maps(e):
    return HIST.rays()[(HIST.rays()[:,0]==e.shard)&(HIST.rays()[:,1]==e.slot),2:]


def slices(e):
    return pairs17.cohorts(e.shard,e.slot)


def contact(e):
    h=EARLY["selection"][f"{e.shard}_{e.slot}"]
    return h if h and h["gain"]>=EARLY["minimum_contrast"] else None


def dim(t,eps,mode):
    """Remove all spatial structure from the selected eight observations.
    Preserve each channel's mean colour, use the observation's median range,
    never alter motion, instructions, rewards, fixation or actions.
    """
    if mode not in ("active","control"):
        return
    for i,e in enumerate(eps):
        x=contact(e)
        if x is None:
            continue
        take=t["valid"][i]&(t["ts"][i]>=x[mode])&(t["ts"][i]<x[mode]+x["length"])
        pic=t["frames"][i,take].float()
        t["frames"][i,take]=pic.mean((1,2),keepdim=True).round().to(t["frames"].dtype)
        t["range"][i,take]=t["range"][i,take].median(-1,True).values

