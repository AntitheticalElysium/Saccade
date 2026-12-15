"""Restore an active 40% look-token eye into a four-store long update."""
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import json

import numpy as np
import torch
import yaml

from saccade import train as T,predictive_eye as PE
from .fork import E,OUT
from .speed import install


def main():
    torch.set_num_threads(2)
    install()
    PE.Head=E.ARM.LookHead
    PE.select_sites=E.ARM.JOINT.sites
    cfg=yaml.safe_load((E.HERE.parent/"20261205_ap1_canonical_preflight/shadow_candidate.yaml").read_text())
    cfg["p1"].update(frames=6144,checkpoint_every_fraction=1/6)
    cfg["p1"]["monitor"]["windows"]=2
    cfg["optimizer"]["warmup_frames"]=512
    cfg["edm"]["shortcut"]["bootstrap_start"]=0
    cfg["fixation"]["predictive_eye"].update(label_after_frames=0,release_after_frames=0,label_interval=1024,
                                             sites=4,bootstrap_sites=4,replay_sites=24,bootstrap_steps=3,head_steps=2)
    times=[]
    write=T.atomic_checkpoint
    def save(ck,path):
        start=perf_counter()
        write(ck,path)
        times.append(perf_counter()-start)
    def fixture(model,eye,eps):
        return dict(visual_lower=.002,rare_reward_lower=-.01 if eye.last_validation_frame<0 else .01)
    with TemporaryDirectory(dir=OUT) as p,patch.object(T,"atomic_checkpoint",save):
        from pathlib import Path
        dest=Path(p)
        for limit in (3,4):
            m=T.p1(cfg,19,dest,updates=limit,n_episodes=48,log_every=1,evaluate_eye=fixture)
            del m
            torch.cuda.empty_cache()
            ck=E.load(dest/"latest.pt")
            assert ck["state"]["update"]==limit
            assert ck["fixation_controller"]["rung"]==limit-1
            assert ck["fixation_controller"]["trace_rows"]==ck["state"]["frames"]
            assert ck["place"] is not None
            del ck
        logs=[json.loads(r) for r in (dest/"log.jsonl").read_text().splitlines()]
        assert len([x for x in logs if "monitor" in x])==4
        assert [x["steps"] for x in logs if "steps" in x]==[64,64,64,256]
        assert all(np.isfinite(x["monitor"]["g1"]) for x in logs if "monitor" in x)
        receipt=dict(steps=[64,64,64,256],frames=7168,active_resume=True,synthetic_evidence=True,
                     checkpoint_seconds=times,checkpoint_bytes=(dest/"latest.pt").stat().st_size)
        (OUT/"resume.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
