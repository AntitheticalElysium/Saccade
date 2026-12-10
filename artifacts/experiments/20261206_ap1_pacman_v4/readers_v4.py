"""The v4 panel's Pac-Man tracker, refitted for a v4 checkpoint (PLAN.md, Judging) the way v2's was fitted: the world
test's `fit_tracker` (20261204_ap1p_world_test/diagnose.py: same network, steps and seed) on every frame of the v2
world test's TRAIN games, with that archive's exact positions. Only the tokens change: the checkpoint's own encoder
on the same frames. DEV: 40 of the archive's DEV games, read as diagnose.fit reads them.
- 12-07 first attempt: 20261205_state_display/fit.py's fit_player (pixel labels, 10k frames). Its factual floor on the
  v4 panel was 64/100 against v2's 89/100, so it could not judge the world. Replaced by this script.
Saved as a StateReader bundle with the player head (the panel reads only it) and the world's digest.
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m artifacts.experiments.20261206_ap1_pacman_v4.readers_v4 CKPT OUT"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from saccade import data as D, model as M, train as T
from artifacts.pacman_display.readers import ARCHIVE

DIAG = importlib.import_module("artifacts.experiments.20261204_ap1p_world_test.diagnose")
GH = importlib.import_module("artifacts.experiments.20261206_ap1_pacman_v4.ghosts_v4")
CFG = {"data": {"corpus": "artifacts/pacman_v2", "monitor_fraction": .05}}


def main():
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    source = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    encoder = M.Perception(source["cfg"]).cuda().eval()
    encoder.load_state_dict({k.removeprefix("perception."): v for k, v in source["model"].items() if k.startswith("perception.")})
    split = D.load_split(CFG)
    data = {}
    for name, games in (("train", None), ("dev", np.sort(np.random.default_rng(1205).choice(167, 40, replace=False)))):
        with np.load(ARCHIVE / f"tokens_{name}.npz") as z:
            off, pos = z["offsets"], z["pos"]
        ids = np.arange(len(off) - 1) if games is None else games
        np.testing.assert_array_equal(D.frame_offsets(split[name][:len(off) - 1]), off)
        P = GH.tokens(encoder, split[name], ids)
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in ids])
        assert len(P) == len(rows)
        data[name] = (P.float().numpy(), pos[rows])
        print(name, len(P), "frames", flush=True)
    DIAG.DEV = torch.device("cuda")
    trk = DIAG.fit_tracker(*data["train"])
    r = DIAG.apply(trk, data["dev"][0], "tracker")
    pos = data["dev"][1]
    has, found = np.isfinite(pos[:, 0]), np.isfinite(r[:, 0])
    err = DIAG.gap(r[has & found, :2], pos[has & found])
    report = {"world_sha256": T.file_sha256(ckpt), "train_frames": len(data["train"][0]), "dev_frames": len(pos),
              "present_found": float(found[has].mean()), "absent_found": float(found[~has].mean()),
              "median_px": float(np.median(err)), "within_8px": float((err <= 8).mean())}
    torch.save({"player": {k: v.cpu() for k, v in trk.state_dict().items()}, "world_sha256": report["world_sha256"]}, out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
