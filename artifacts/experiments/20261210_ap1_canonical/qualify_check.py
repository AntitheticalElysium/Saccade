"""The canonical release test (saccade.predictive_eye.qualify) on a trained world and eye, before any AP1 run.

World: the frozen Craftax P1.5 past-glimpse world (20261203_past_glimpse_route, 3,000 updates), loaded as
20261208_craftax_eye_only/train.py's load_world does, with the canonical eye settings. Heads:
  trained: that experiment's 5,000-update look head (candidate v1213; Codex 12-10: at 100% it improved ordinary visual,
           nonzero-reward and terminal forecasts against an independent uniform tape on DEV);
  null:    an untrained look head (zero last layer: every window equal, so it samples uniformly), the test's own noise.
Writes run/qualify_check.json. Run: MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261210_ap1_canonical.qualify_check
"""
import copy
import json
from pathlib import Path
from time import perf_counter

import torch

from saccade import data as D, model as M, predictive_eye as PE, train as TR

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CONFIG = EXP / "20261116_p15/run/ckpt_10.pt"
WORLD = EXP / "20261203_past_glimpse_route/run/route/chooser/model_3000.pt"
EYE = EXP / "20261208_craftax_eye_only/run/train/eye_5000.pt"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def world(device):
    base = load(CONFIG)["cfg"]
    cfg = copy.deepcopy(base)
    cfg["heads"].pop("gaze_forecast")
    cfg["losses"]["groups"] = [g for g in base["losses"]["groups"] if g != "G5"]
    cfg["denoiser"]["past_glimpses"] = True
    cfg["fixation"] = copy.deepcopy(TR.load_cfg()["fixation"])
    model = M.M0(cfg)
    state, keys = load(WORLD)["model"], model.state_dict().keys()
    assert all(k.startswith(("gaze_forecast.", "denoiser.look.")) for k in state.keys() - keys)
    packed = {k: state[k] for k in keys}
    rows = [base["losses"]["groups"].index(g) for g in cfg["losses"]["groups"]]
    for k in ("harmoniser.log_sigma", "harmoniser.mu"):
        packed[k] = packed[k][rows]
    model.load_state_dict(packed)
    return cfg, model.to(device).eval().requires_grad_(False)


def main():
    torch.set_num_threads(2)
    dev = torch.device("cuda")
    cfg, model = world(dev)
    episodes = D.load_split(cfg)["monitor"]
    out = {"monitor_episodes": len(episodes), "settings": cfg["fixation"]["predictive_eye"]["release"]}
    trained = load(EYE)["eye"]
    for name in ("trained", "null"):
        eye = PE.Controller(model, cfg, HERE / "run", dev, 1)
        if name == "trained":
            eye.candidate.load_state_dict(trained["candidate"])
            for k in ("mean", "std", "scale"):
                getattr(eye, k).copy_(trained[k])
            eye.version = trained["version"]
        eye.initialized = True
        t0 = perf_counter()
        readings = PE.qualify(model, eye, episodes)
        out[name] = {"seconds": perf_counter() - t0, "readings": readings}
        print(name, json.dumps(out[name]), flush=True)
    (HERE / "run").mkdir(exist_ok=True)
    (HERE / "run/qualify_check.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
