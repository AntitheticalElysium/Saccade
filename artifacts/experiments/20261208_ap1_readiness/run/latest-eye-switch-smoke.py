"""Disposable staged AP1 test of the latest look head and a 64-to-256 resume."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from importlib import import_module

import torch
import yaml
from saccade import predictive_eye as PE, train as T

root = Path("artifacts/experiments")
arm = import_module("artifacts.experiments.20261207_ap1p4_joint_look.train")
out = root / "20261208_ap1_readiness/run"
cfg = yaml.safe_load((root / "20261205_ap1_canonical_preflight/shadow_candidate.yaml").read_text())
cfg["p1"].update(frames=6144, checkpoint_every_fraction=1/6)
cfg["p1"]["monitor"]["windows"] = 2
cfg["optimizer"]["warmup_frames"] = 512
cfg["edm"]["shortcut"]["bootstrap_start"] = 0
cfg["fixation"]["predictive_eye"].update(label_after_frames=0, release_after_frames=0, label_interval=1024,
                                        sites=4, bootstrap_sites=4, replay_sites=24, bootstrap_steps=3, head_steps=2)
torch.set_num_threads(2)


def fixture(model, eye, episodes):
    assert eye.initialized and episodes
    return dict(visual_lower=.002, rare_reward_lower=-.01 if eye.last_validation_frame<0 else .01)


with TemporaryDirectory(prefix="ap1-look-switch-", dir=out) as tempdir:
    p = Path(tempdir)
    with patch.object(PE,"Head",arm.LookHead), patch.object(PE,"select_sites",arm.JOINT.sites):
        model = T.p1(cfg,19,p,updates=3,n_episodes=48,log_every=1,evaluate_eye=fixture)
        del model
        torch.cuda.empty_cache()

        def read():
            return torch.load(p / "latest.pt", weights_only=False, map_location="cpu", mmap=True)

        ck = read()
        assert ck["state"]["update"]==3 and ck["fixation_controller"]["rung"]==2
        old = ck["fixation_controller"]["labelled"]
        del ck
        print("resuming after 64-step chunks", flush=True)
        model = T.p1(cfg,19,p,updates=4,n_episodes=48,log_every=1,evaluate_eye=fixture)
        del model
        ck = read()
        eye = ck["fixation_controller"]
        assert ck["state"]["update"]==4 and ck["state"]["frames"]==7168 and ck["place"] is not None
        assert eye["rung"]==3 and eye["labelled"]>old and eye["trace_rows"]==7168
        log = [json.loads(line) for line in (p / "log.jsonl").read_text().splitlines()]
        assert any(r.get("steps")==256 and r["update"]==4 for r in log)
        monitors = [r for r in log if "monitor" in r]
        assert len(monitors)==4 and all(math.isfinite(r["monitor"]["g1"]) for r in monitors)
        result = dict(updates=4, frames=7168, chunk_shapes=[64,256], restored=True,
                      bootstrap_alternatives=49, online_alternatives=4, labels_before=old, labels_after=eye["labelled"],
                      final_rung=eye["rung"], qualification="synthetic fixture", monitors=monitors)
        (out/"latest-eye-switch.json").write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps({k:v for k,v in result.items() if k!="monitors"}), flush=True)
        del ck
