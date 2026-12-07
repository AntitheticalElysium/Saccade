"""Count the exact fine-tune's observed restart and reward targets without decoding pixels."""
from collections import Counter
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from saccade import data as D

from .temporal import RUN

COVERAGE=importlib.import_module("artifacts.experiments.20261206_pacman_failure_localization.coverage")
STEM=RUN.parent.parent/"20261207_ap1p4_finetune/run"


def main():
    torch.set_num_threads(1)
    start=torch.load(STEM.parent.parent/"20261206_ap1_pacman_v4/run/world/ckpt_10.pt",
                     map_location="cpu",mmap=True,weights_only=False)
    end=torch.load(STEM/"regraded/ckpt_33.pt",map_location="cpu",mmap=True,weights_only=False)
    episodes=D.load_split(end["cfg"])["train"]
    prefix=end["cfg"]["data"]["context_prefix"]
    feed=D.Streams(episodes,end["cfg"]["data"]["streams"],prefix,end["world_seed"])
    feed.load_state(start["streams"])
    counts=Counter()
    tags={}
    # A restart counts as a complete clock only when its onset is visible in the source episode.
    # Fine-tuning continues the same episode stream across chunk boundaries.
    def inspect(_episodes,rows,_offsets,_sensor):
        for lane in rows:
            for r in lane[prefix:]:
                i,_,t=r[:3]
                if i not in tags:
                    f=D.episode_fields(episodes[i])
                    events,_=COVERAGE.clocks(f["game_state"].numpy())
                    timeline={}
                    for name in ("ready","terminal","ready_with_visible_clock_start"):
                        for k in events.get(name,()):
                            timeline.setdefault(k,[]).append(name)
                    reward=f["rewards"].numpy()
                    for label,value in (("pellet",10),("energizer",50),("bell",3000),("key",5000)):
                        for k in np.flatnonzero(reward==value)+1:
                            timeline.setdefault(int(k),[]).append(label)
                    tags[i]=timeline
                counts.update(tags[i].get(t,()))
        return None

    total=end["state"]["update"]-start["state"]["update"]
    windows={}
    with patch.object(D,"gather",inspect):
        for u in range(1,total+1):
            feed.next(64)
            if u in (500,2000,2500,3000,3500,total):
                windows[u]=dict(counts)
                print(u,windows[u],flush=True)
    observed=feed.state()
    expected=end["streams"]
    assert all(observed[k]==expected[k] for k in ("rng","queue","uid","cur","t"))
    (RUN/"step4000"/"exposure.json").write_text(json.dumps(dict(updates=total,frames=total*1024,
                    windows=windows,stream_cursor_matches=True),indent=2)+"\n")


if __name__=="__main__":
    main()
