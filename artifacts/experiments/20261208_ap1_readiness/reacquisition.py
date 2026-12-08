"""Check distant track replacement against fixed replays and real frames."""
from contextlib import nullcontext
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

REPLAY=importlib.import_module("artifacts.experiments.20261208_display_response.summary")
TRACK=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.player_track")
DISPLAY=importlib.import_module("artifacts.experiments.20261207_ap1p4_demo.presented")
OUT=Path(__file__).resolve().parent/"run"


def confirmed(track, point, gap, candidates):
    if not track.hidden or point is None:
        return False
    if gap <= 14+8*track.hidden:
        return track.hits>=2 or track.hidden>=7
    if track.hits>=3:
        return True
    if track.hits!=2 or track.hidden<2:
        return False
    sources=candidates()
    return len(sources)>1 and all(source.select(point,10,.15)[0] is not None for source in sources)


def measure(rows):
    phase=np.array([row["phase"] for row in rows])
    x=np.stack([REPLAY.xy(row) for row in rows])
    result=[]
    for i in range(5):
        shown=np.isfinite(x[:,i,0])
        indices=np.flatnonzero(shown & (phase==0))
        starts,ends=indices[:-1],indices[1:]
        travel=TRACK.distance(x[starts,i],x[ends,i])
        elapsed=ends-starts
        far=(elapsed>1)&(travel>16)&(travel>14+8*(elapsed-1))
        short=far&(elapsed<=7)
        result.append([int(far.sum()),int(short.sum()),int(((phase==0)&~shown).sum())])
    return np.asarray(result).tolist()


@torch.inference_mode()
def main():
    torch.set_num_threads(2); OUT.mkdir(exist_ok=True)
    reader=REPLAY.T.PLAY.load_reader(REPLAY.T.READER); models=REPLAY.models()
    result={}
    for label in ("real","dream"):
        result[label]={}
        for k in range(10):
            data=torch.load(REPLAY.OUT/f"{label}{k}.pt",map_location="cpu",weights_only=False)
            if label=="dream":
                data["pair"]=torch.load(REPLAY.OUT/f"long{k}.pt",weights_only=True)["pair"]
            REPLAY.score(data,reader,*models)
            current={}
            for name,context in (("prior",nullcontext()),("qualified",patch.object(DISPLAY.PresentedTrack,"confirmed",confirmed))):
                with context:
                    rows=REPLAY.variant(REPLAY.MODE,data,reader)
                current[name]=dict(gaps=measure(rows),metrics=REPLAY.tracks(rows,None,data["truth"] if label=="real" else None,data["phase"]))
            result[label][k]=current
            print(label,k,flush=True)
        (OUT/"reacquisition.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
