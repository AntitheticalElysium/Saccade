"""Check recovery from an existing canonical smoke checkpoint, including trace rollback."""
from importlib import import_module
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from saccade import data as D, model as M, predictive_eye as PE, train as T

HERE = Path(__file__).resolve().parent
SMOKE = import_module("artifacts.experiments.20261210_ap1_canonical.smoke")


def equal(a,b):
    if isinstance(a,torch.Tensor): return torch.equal(a,b)
    if isinstance(a,np.ndarray): return np.array_equal(a,b)
    if isinstance(a,dict): return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(equal(k,j) for k,j in zip(a,b))
    return a==b


def main():
    torch.set_num_threads(2)
    root=SMOKE.HERE/"run/smoke_split"
    cfg=SMOKE.recipe(); provenance=T.run_provenance(cfg)
    ck=torch.load(root/"ckpt_01.pt",map_location="cpu",weights_only=False,mmap=True)
    T.validate_resume(ck,cfg,1,provenance)
    world=M.M0(cfg)
    world.load_state_dict(ck["model"])
    opt=torch.optim.AdamW(world.param_groups(),lr=cfg["optimizer"]["lr"])
    opt.load_state_dict(ck["opt"])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        (p/"latest.pt").symlink_to(root/"ckpt_01.pt")
        for name in ("predictive_gaze.jsonl","predictive_gaze.bin"):
            shutil.copyfile(root/name,p/name)
        eye=PE.Controller(world,cfg,p,torch.device("cpu"),1)
        eye.load_state(ck["fixation_controller"])
        fields=eye.state()
        eye_state=all(equal(value,fields[k]) for k,value in ck["fixation_controller"].items())
        trace=(p/"predictive_gaze.bin").read_bytes()
        log=(p/"predictive_gaze.jsonl").read_bytes()
        checks=dict(model=equal(world.state_dict(),ck["model"]),optimizer=equal(opt.state_dict(),ck["opt"]),
                    eye=eye_state,restored_fields=list(fields),
                    trace=(trace==(root/"predictive_gaze.bin").read_bytes()[:len(trace)]) and len(trace)==PE.TRACE.itemsize*fields["trace_rows"],
                    gaze_log=(log==(root/"predictive_gaze.jsonl").read_bytes()[:len(log)]) and len(log)==fields["log_bytes"],
                    restored_training_share=float(eye.mixture),state=ck["state"])
        assert all(checks[k] for k in ("model","optimizer","eye","trace","gaze_log"))
    (HERE/"checkpoint_restore.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(checks)


if __name__=="__main__": main()
