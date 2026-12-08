"""Prepare identical old and new display inputs for fast paired comparisons."""
import numpy as np
from importlib import import_module
import torch
from saccade import data as D
from .samples import T,OUT

OLD=import_module("artifacts.experiments.20261208_actor_continuity.audit")

def main():
    torch.set_num_threads(2)
    reader=T.PLAY.load_reader(T.READER)
    sup=T.PLAY.Supplement(reader,T.SUP/"hidden-reader.pt")
    enc,cfg=T.PLAY.REFIT.frozen_encoder(T.CKPT)
    eps=D.load_split(cfg)["dev"]
    for k in range(10):
        sample=np.load(T.OUT/f"tape{k}.npz")
        ep=eps[int(sample["index"])]
        i=int(sample["prefix"])-1
        n=len(sample["p"])+1
        f=D.episode_fields(ep)
        truth=np.load(T.OUT/f"truth-{k}.npz")
        assert len(truth["truth"])==n
        with torch.inference_mode():
            frames=D.frames_of(ep,i,i+n-1)
            real=torch.cat([enc.periphery(b)[0] for b in torch.from_numpy(frames).split(24)])
        dream=torch.from_numpy(np.concatenate([sample["initial"].reshape(1,81,16),sample["p"]]))
        for label,p,h in (("dream",dream,torch.tensor(sample["h"])),("real",real,None)):
            raw,rows,evidence,_,terminal=OLD.prepare(reader,sup,p,h,bool(sample["terminal"]) and h is not None)
            for row in rows:
                row.pop("pellets",None)
            torch.save(dict(p=p,rows=rows,evidence=evidence,h=h,terminal=terminal,
                            truth=truth["truth"],phase=truth["true_phase"],keys=sample["keys"]),
                       OUT/f"{label}{k}.pt")
        print(k,n,flush=True)

if __name__=="__main__":
    main()
