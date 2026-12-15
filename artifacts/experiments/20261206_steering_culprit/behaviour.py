"""Do the pilots' sharper conditional means turn into sampled turns, and what do they cost elsewhere?
- sealed: Codex's 96 right-angle DEV roots, the turn and straight arms' first 4 keys dreamed with each world (K = 4,
  one seed per root shared by arms and worlds), scored by Codex's scorer (first-frame direction); v2's tracker reads all
  (the pilots share v2's perception up to 500 updates; its factual reading checked below)
- monitor: the native fixed G1 monitor (TR.monitor, v2's recipe) on 400 held-out windows
PYTHONPATH=. MAMBA_DETERMINISTIC=1 .venv/bin/python -m artifacts.experiments.20261206_steering_culprit.behaviour [NAME ...]
(names given: only those worlds, merged into run/behaviour.json)"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, train as T
from artifacts.pacman_display.world import WorldSession, load_world

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DEV = torch.device("cuda")
SCORE = importlib.import_module("artifacts.experiments.20261205_pacman_v3_data.score")
DIAG = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
WORLDS = {"control": HERE / "run" / "pilot_control" / "pilot_control.pt", "caer": HERE / "run" / "pilot_caer" / "pilot_caer.pt",
          "dose": HERE / "run" / "pilot_dose" / "pilot_dose.pt", "noise": HERE / "run" / "pilot_noise" / "pilot_noise.pt",
          "frames": HERE / "run" / "pilot_frames" / "pilot_frames.pt",
          "caer_paper": HERE / "run" / "pilot_caer_paper" / "pilot_caer_paper.pt"}


@torch.inference_mode()
def main():
    panel = json.loads((EXP / "20261205_pacman_v3_data" / "run" / "sealed_dev_panel.json").read_text())
    track = DIAG.Tracker().to(DEV).eval()
    track.load_state_dict(torch.load(EXP / "20261204_ap1_pacman_v2" / "run" / "diagnose" / "readers.pt", map_location=DEV,
                                     weights_only=True)["tracker"])
    target = HERE / "run" / "behaviour.json"
    out = json.loads(target.read_text()) if sys.argv[1:] and target.exists() else {}
    for name, path in WORLDS.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        model, cfg = load_world(path, DEV)
        eps = D.load_split(cfg)["dev"]
        tracks = {a: np.full((96, 16, 2), np.nan) for a in ("turn", "straight")}
        for i, r in enumerate(panel["trials"]):
            for a in tracks:
                w = WorldSession(model, cfg, eps, r["source_index"], r["frame"], 1206 + i)
                for t, k in enumerate(r["branches"][a]["keys"][:4]):
                    xy, _ = track.read(w.step(int(k)).periphery[None].to(DEV).float())
                    tracks[a][i, t] = xy[0].cpu().numpy()
        s = SCORE.measure({**panel, "trials": panel["trials"]}, {a: v for a, v in tracks.items()})
        mon = T.monitor(model, cfg, D.load_split(cfg)["monitor"], n_windows=400)
        out[name] = {"turn_first_direction": s["arms"]["turn"]["first_direction_correct"],
                     "turn_went_straight": s["arms"]["turn"]["first_alternate_direction"],
                     "straight_first_direction": s["arms"]["straight"]["first_direction_correct"],
                     "both_first_directions": s["both_first_directions_correct"],
                     "turn_speed": s["arms"]["turn"]["first_relative_speed"], "monitor_g1": mon["g1"],
                     "monitor_g1_by_level": mon["g1_by_level"]}
        print(name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out[name].items() if k != "monitor_g1_by_level"}), flush=True)
        del model
        torch.cuda.empty_cache()
        target.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
