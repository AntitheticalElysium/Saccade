"""Check late failing frames with the same frozen model given factual history again."""
import importlib
import json

import numpy as np
import torch

from saccade import data as D

from .motion_rank import DEMO, RUN
from .proposals import PLAY
from .study import TRACK

P4=importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.panel_v4")


@torch.inference_mode()
def readable(reader, z):
    p=TRACK.mapped(reader,torch.as_tensor(z).float())
    xy,score=reader.player.read(p)
    phase=reader.heads(p)[-1][:,:6].argmax(-1)
    xy[(score<reader.player_threshold) | (phase!=0)]=float("nan")
    return xy.numpy(), phase.numpy()


def main():
    torch.set_num_threads(2)
    model,cfg=DEMO.AUDIT.V4.load(DEMO.STOP,torch.device("cpu"))
    eps=D.load_split(cfg)["dev"]
    reader=PLAY.load_reader(DEMO.FULL_READER)
    test=json.loads((RUN/"long-baseline-steer-guarded.json").read_text())
    rng=np.random.default_rng(501103)
    report={}
    for mode in ("baseline","steer"):
        queries=[]
        for r in test[mode]:
            p=r["prefix"]; e=eps[r["index"]]
            with np.load(RUN/f"long-{mode}-{r['case']}.npz") as data:
                xy,_=readable(reader,data["periphery"])
            f=D.episode_fields(e)
            actual=np.asarray(f["game_state"][p:p+len(xy)])
            candidates=np.flatnonzero((actual==0)&~np.isfinite(xy[:,0])&(np.arange(len(xy))>=128))
            for i in sorted(rng.permutation(candidates)[:12]):
                queries.append((r["index"],p+int(i)))
        measure={"root_count":len(queries),"real_visible":[0,0],"native_visible":[0,0],"within8":[0,0]}
        for j in range(0,len(queries),8):
            seq=queries[j:j+8]
            snaps=[P4.warm_short(model,cfg,eps,i,t,48) for i,t in seq]
            actions=[int(D.episode_fields(eps[i])["actions_taken"][t-1]) for i,t in seq]
            frames=np.stack([D.frames_of(eps[i],t,t)[0] for i,t in seq])
            positions=[DEMO.REFIT.P.pixels(z)[0] for z in frames]
            truth=np.asarray([pos if pos is not None else (np.nan,np.nan) for pos in positions])
            true=np.isfinite(truth[:,0])
            for k,seed in enumerate((12473,12479)):
                parts=P4.PANEL.FIRST.coarse(model,cfg,snaps,actions,seed+j,False)
                xy,_=readable(reader,parts)
                measure["native_visible"][k]+=int((np.isfinite(xy[:,0])&true).sum())
                measure["real_visible"][k]+=int(true.sum())
                measure["within8"][k]+=int((TRACK.distance(xy,truth)<=8).sum())
        report[mode]=measure
    (RUN/"history-recovery.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()
