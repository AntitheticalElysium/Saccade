"""Matched timing of the canonical trainer with the optional detached eye weight cache."""
import argparse
from importlib import import_module
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from saccade import train as T

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"20261208_ap1_handoff_speed/run/trained_memory/native/latest.pt"

def main(cache):
    torch.set_num_threads(2)
    cfg=T.load_cfg()
    original=torch.load(SOURCE,map_location="cpu",weights_only=False,mmap=True)
    eye=original["fixation_controller"]
    assert eye['initialized'] and eye['served_version']>0
    for k in ('rung','last_validation_frame'):eye.pop(k,None)
    eye.update(settings=cfg["fixation"]["predictive_eye"],trace_rows=0,log_bytes=0)
    original.update(cfg=cfg,provenance=T.run_provenance(cfg),state=dict(frames=12492*1024, update=12492,next_ckpt=1))
    if cache:
        import_module("artifacts.experiments.20261208_ap1_speed_eye.fast").install()
    with tempfile.TemporaryDirectory(prefix="ap1-review-timing-") as tmp:
        d=Path(tmp)
        T.atomic_checkpoint(original,d/"latest.pt")
        seed=original["world_seed"]
        del original,eye
        T.p1(cfg,seed,d,updates=12505,checkpoints=False,log_every=1)
        rows=[json.loads(s) for s in (d/"log.jsonl").read_text().splitlines()]
        times={str(step):[r["sec_per_update"] for r in rows if r.get("steps")==step][1:] for step in (64,256)}
        assert [len(t) for t in times.values()]==[7,4]
        means={k:float(np.mean(v)) for k,v in times.items()}
        result=dict(means=means,seconds=times,peak_gib=max(r.get("peak_gib",0) for r in rows),training_h=(12500*means["64"]+3125*means["256"])/3600)
        (HERE/f"timing_{'cached' if cache else 'canonical'}.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",action="store_true")
    main(p.parse_args().cache)
