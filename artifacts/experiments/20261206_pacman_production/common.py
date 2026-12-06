"""Lineage, telemetry, and predeclared gates for the production corpus."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/"run"
BASELINE=HERE.parent/"20261206_pacman_redesign"/"comparison.json"
TURN="open_junction_legal_turn_executed"
REVERSE="reversal_frame"
SUSTAINED={f"release_reaches_{n}":n for n in (6,12,15,17)}
ORDINARY=("pellet","energizer_eaten","fright_start","fright_end","ghost_eaten","ghost_eaten_blinky",
          "ghost_eaten_pinky","ghost_eaten_inky","ghost_eaten_clyde","fruit_spawn","fruit_eaten",
          *(f"fruit_eaten_{n}" for n in ("cherry","strawberry","orange","apple","melon","galaxian","bell")),
          "fruit_timeout","death","ready_restart","ready_new_level","play_enter","maze_clear","game_over",
          "extra_life","player_tunnel_wrap","right_angle_frame","command_all_0","active_request_release","key_runs_0")
COUNT_KEYS=tuple(dict.fromkeys((TURN,REVERSE,"active","stationary_active",*ORDINARY,*SUSTAINED,
                                "fruit_eaten_key","ghost_chain_1600")))


def records(file):
    with file.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rates():
    old=json.loads(BASELINE.read_text())["history"]
    v2,v3=[old[k]["per_million"] for k in ("v2","v3")]
    floors={k:max(v2.get(k,0),v3.get(k,0))/1e6 for k in ORDINARY}
    for arm in ("v2","v3"):
        for name,count in old_release_counts(arm).items():
            floors[name]=max(floors.get(name,0),count/old[arm]["observations"])
    floors.update({TURN:3*v2[TURN]/1e6,REVERSE:2*v2[REVERSE]/1e6})
    return floors,v2["stationary_active"]/1e6


def old_release_counts(arm):
    duration=json.loads((HERE/"release_duration_reference.json").read_text())[arm]
    return {key:sum(count for length,count in duration.items() if int(length)>=n) for key,n in SUSTAINED.items()}


def role(row):
    if row["role"] in ("complete","dense","event"): return row["role"]
    # The support-source seed populations are mutually exclusive by design.
    kind=(row["seed"]//10)%10
    return "fork" if kind<6 else ("dense" if kind<8 else "event")


def source_files(waves):
    return [f for wave in waves for f in sorted(RUN.glob(f"{wave}_[0-9]*.jsonl"))
            if re.fullmatch(f"{wave}_[0-9]+.jsonl",f.name)]


class Catalog:
    def __init__(self,waves,first_seed=None,last_seed=None):
        self.source={}
        self.jobs={}
        for wave in waves:
            self.jobs.update({r["key"]:r for r in records(RUN/f"{wave}_jobs.jsonl")
                              if (first_seed is None or r["job"]["seed"]>=first_seed)
                              and (last_seed is None or r["job"]["seed"]<last_seed)})
        for f in source_files(waves):
            with f.open("rb") as h:
                while True:
                    off=h.tell()
                    l=h.readline()
                    if not l:break
                    if not l.endswith(b"\n"):break
                    r=json.loads(l)
                    if r["key"] not in self.jobs: continue
                    if r["key"] in self.source: raise ValueError(f"Duplicate source {r['key']}")
                    self.source[r["key"]]=(f,off)
        assert self.source.keys()==self.jobs.keys(), (len(self.source),len(self.jobs))

    def get(self,k):
        f,off=self.source[k]
        with f.open("rb") as h:
            h.seek(off)
            r=json.loads(h.readline())
        assert r["key"]==k
        # These two telemetry counts can be reconstructed exactly from the
        # recorded commands and the paired pre/post phase observations.
        for name,indices in release_events(r["stream"]).items():
            if name not in SUSTAINED:assert r["c"].get(name,0)==len(indices),(k,name)
            r["c"][name]=len(indices)
            r["events"][name]=indices
        return r


def release_events(trace,initial=True):
    all_releases=[]
    active_releases=[]
    release_starts=[]
    long={n:[] for n in SUSTAINED.values()}
    consecutive=0
    for t in range(1,len(trace)):
        if trace[t][0]==0:
            consecutive+=1
            all_releases.append(t)
            if trace[t-1][4]==trace[t][4]==0:active_releases.append(t)
            if (initial and t==1) or trace[t-1][0]!=0:release_starts.append(t)
            if consecutive in long:long[consecutive].append(t)
        else:
            consecutive=0
    return {"command_all_0":all_releases,"active_request_release":active_releases,"key_runs_0":release_starts,
            **{name:long[n] for name,n in SUSTAINED.items()}}


def aggregate(row):
    return {k:int(row["c"].get(k,0)) for k in COUNT_KEYS}


def window(row,lo,hi):
    assert 0<=lo<hi<=len(row["stream"])
    out={}
    for k,seq in row["events"].items():
        if k in COUNT_KEYS:
            a,b=np.searchsorted(seq,[lo+SUSTAINED.get(k,1),hi])
            if a>b:a=b
            out[k]=int(b-a)
    return out


def counts_sum(rows):
    total=Counter()
    for row in rows: total.update(row)
    return {k:int(total[k]) for k in COUNT_KEYS}
