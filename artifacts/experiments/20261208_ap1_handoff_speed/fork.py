"""Fork the same warmed Craftax eye; hold the real observations and teacher budget fixed."""
from importlib import import_module
from pathlib import Path
import json
import numpy as np
import torch
from saccade import data as D, predictive_eye as PE, model as M, train as T

E = import_module("artifacts.experiments.20261208_craftax_eye_only.train")
BASE = E.HERE / "run/train/eye_1500.pt"
OUT = Path(__file__).parent / "run"
SHARES = {"uniform": [0.]*4, "fixed40": [.4]*4, "fixed80": [.8]*4, "ramp":[.2,.4,.6,.8]}
SHARES["late40"]=[0.,0.,.4,.4]
SHARES["to40"]=[.2,.2,.4,.4]
N = 16


def controller(world,cfg,folder,device):
    PE.Head = E.ARM.LookHead
    PE.select_sites = E.ARM.JOINT.sites
    return E.ARM.Controller(world,cfg,folder,device,E.SEED)


def main():
    torch.set_num_threads(2)
    dev=torch.device("cuda")
    cfg,world=E.load_world(dev)
    eps=D.load_split(cfg)["train"]
    OUT.mkdir(parents=True, exist_ok=True)
    for name,shares in SHARES.items():
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        if (folder/"final.pt").exists():
            continue
        ck=E.load(BASE,dev)
        assert ck["fingerprint"]==E.fingerprint(world)
        streams=D.Streams(eps,16,8,E.SEED,D.frame_offsets(eps))
        streams.load_state(ck["streams"])
        carry,cache,record=ck["carry"],ck["cache"],ck["record"]
        eye=controller(world,cfg,folder,dev)
        eye.load_state(dict(ck["eye"],trace_rows=0,log_bytes=0))
        for phase,share in enumerate(shares):
            eye.published.load_state_dict(eye.candidate.state_dict())
            eye.served_version=eye.version
            eye.rung=PE.RAMP.index(share)
            eye.mixture.fill_(share)
            counts=np.zeros(49,np.int64)
            for j in range(N):
                update=1500+phase*N+j
                chunk=streams.next(64)
                eye.prepare(chunk,streams,carry,cache,record,E.ARM.START_FRAMES+1024*update,E.ARM.START+update)
                counts+=np.bincount(eye.pending[1]["window"],minlength=49)
                for rows in np.array_split(np.arange(16),2):
                    c,b,r=E.frozen_step(world,D.select(chunk,rows),M.carry_rows(carry,rows),cache[rows],record[rows],cfg,eye.capture(rows))
                    M.carry_put(carry,rows,c)
                    cache[rows],record[rows]=b,r
                eye.learn(1024)
            print(json.dumps(dict(name=name,phase=phase,share=share,labels=eye.labelled,
                                  updates=eye.updates,peak=counts.max()/counts.sum())),flush=True)
            assert eye.labelled==6000+(phase+1)*N*4
        T.atomic_checkpoint(eye.state(),folder/"final.pt")
        del eye,ck,carry,cache,record
        torch.cuda.empty_cache()

if __name__=="__main__":
    main()
